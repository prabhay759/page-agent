/**
 * Anthropic Client implementation
 *
 * Speaks Anthropic's native Messages API (`/messages`) directly, as opposed
 * to `OpenAIClient`, which requires an OpenAI-compatible translation layer
 * in front of Claude (e.g. OpenRouter, or a custom proxy).
 */
import * as z from 'zod/v4'

import { InvokeError, InvokeErrorTypes } from './errors'
import type {
	InvokeOptions,
	InvokeResult,
	LLMClient,
	Message,
	ResolvedLLMConfig,
	Tool,
} from './types'

const ANTHROPIC_VERSION = '2023-06-01'

// Anthropic requires max_tokens; there is no "unbounded" option.
// Override via transformRequestBody if a model needs more.
const DEFAULT_MAX_TOKENS = 8192

/**
 * Client for Anthropic's native Messages API
 */
export class AnthropicClient implements LLMClient {
	config: ResolvedLLMConfig
	private fetch: typeof globalThis.fetch

	constructor(config: ResolvedLLMConfig) {
		this.config = config
		this.fetch = config.customFetch
	}

	async invoke(
		messages: Message[],
		tools: Record<string, Tool>,
		abortSignal?: AbortSignal,
		options?: InvokeOptions
	): Promise<InvokeResult> {
		abortSignal?.throwIfAborted()

		// 1. Convert tools and messages to Anthropic format
		const anthropicTools = Object.entries(tools).map(([name, t]) => zodToAnthropicTool(name, t))
		const { system, messages: anthropicMessages } = toAnthropicMessages(messages)

		let toolChoice: Record<string, unknown> = { type: 'any' }
		if (options?.toolChoiceName && !this.config.disableNamedToolChoice) {
			toolChoice = { type: 'tool', name: options.toolChoiceName }
		}

		const requestBody: Record<string, unknown> = {
			model: this.config.model,
			max_tokens: DEFAULT_MAX_TOKENS,
			messages: anthropicMessages,
			tools: anthropicTools,
			tool_choice: toolChoice,
			...(system && { system }),
		}
		// Only sent if the caller explicitly set it. Most new models throw if this is set.
		if (this.config.temperature !== undefined) {
			requestBody.temperature = this.config.temperature
		}

		let transformedBody: Record<string, unknown> | undefined
		try {
			transformedBody = this.config.transformRequestBody(requestBody)
		} catch (error) {
			throw new InvokeError(
				InvokeErrorTypes.CONFIG_ERROR,
				`transformRequestBody failed: ${(error as Error).message}`,
				error
			)
		}
		const finalRequestBody = transformedBody ?? requestBody

		// 2. Call API
		let response: Response
		try {
			response = await this.fetch(`${this.config.baseURL}/messages`, {
				method: 'POST',
				headers: {
					'Content-Type': 'application/json',
					'anthropic-version': ANTHROPIC_VERSION,
					...(this.config.apiKey && { 'x-api-key': this.config.apiKey }),
				},
				body: JSON.stringify(finalRequestBody),
				signal: abortSignal,
			})
		} catch (error: unknown) {
			if ((error as any)?.name === 'AbortError') throw error
			console.error(error)
			throw new InvokeError(InvokeErrorTypes.NETWORK_ERROR, 'Network request failed', error)
		}

		// 3. Handle HTTP errors
		if (!response.ok) {
			let errorData: any
			try {
				errorData = await response.json()
			} catch (error) {
				if ((error as any)?.name === 'AbortError') throw error
			}
			const errorMessage = errorData?.error?.message || response.statusText

			if (response.status === 401 || response.status === 403) {
				throw new InvokeError(
					InvokeErrorTypes.AUTH_ERROR,
					`Authentication failed: ${errorMessage}`,
					errorData
				)
			}
			if (response.status === 429) {
				throw new InvokeError(
					InvokeErrorTypes.RATE_LIMIT,
					`Rate limit exceeded: ${errorMessage}`,
					errorData
				)
			}
			if (response.status >= 500) {
				throw new InvokeError(
					InvokeErrorTypes.SERVER_ERROR,
					`Server error: ${errorMessage}`,
					errorData
				)
			}
			throw new InvokeError(
				InvokeErrorTypes.UNKNOWN,
				`HTTP ${response.status}: ${errorMessage}`,
				errorData
			)
		}

		// 4. Parse and validate response
		let data: any
		try {
			data = await response.json()
		} catch (error) {
			if ((error as any)?.name === 'AbortError') throw error
			throw new InvokeError(
				InvokeErrorTypes.INVALID_RESPONSE,
				'Response body is not valid JSON',
				error
			)
		}

		// Check stop_reason
		switch (data.stop_reason) {
			case 'tool_use':
			case 'end_turn': // some models stop here even after emitting a tool_use block
			case 'stop_sequence':
				break
			case 'max_tokens':
				throw new InvokeError(
					InvokeErrorTypes.CONTEXT_LENGTH,
					'Response truncated: max tokens reached',
					undefined,
					data
				)
			case 'refusal':
				throw new InvokeError(
					InvokeErrorTypes.CONTENT_FILTER,
					'Content filtered by safety system',
					undefined,
					data
				)
			default:
				throw new InvokeError(
					InvokeErrorTypes.INVALID_SCHEMA,
					`Unexpected stop_reason: ${data.stop_reason}`,
					undefined,
					data
				)
		}

		// Apply normalizeResponse if provided (for fixing format issues automatically)
		const normalizedData = options?.normalizeResponse ? options.normalizeResponse(data) : data

		// Get tool_use block from response
		const toolUseBlock = (normalizedData?.content ?? []).find(
			(block: any) => block?.type === 'tool_use'
		)
		if (!toolUseBlock) {
			throw new InvokeError(
				InvokeErrorTypes.NO_TOOL_CALL,
				'No tool call found in response',
				undefined,
				data
			)
		}

		const tool = tools[toolUseBlock.name]
		if (!tool) {
			throw new InvokeError(
				InvokeErrorTypes.UNKNOWN,
				`Tool "${toolUseBlock.name}" not found in tools`,
				undefined,
				data
			)
		}

		// Validate with schema (Anthropic already gives us parsed JSON, unlike OpenAI's string form)
		const validation = tool.inputSchema.safeParse(toolUseBlock.input)
		if (!validation.success) {
			console.error(z.prettifyError(validation.error))
			throw new InvokeError(
				InvokeErrorTypes.INVALID_TOOL_ARGS,
				'Tool arguments validation failed',
				validation.error,
				data
			)
		}
		const toolInput = validation.data

		// 5. Execute tool
		let toolResult: unknown
		try {
			toolResult = await tool.execute(toolInput)
		} catch (error: unknown) {
			if ((error as any)?.name === 'AbortError') throw error
			throw new InvokeError(
				InvokeErrorTypes.TOOL_EXECUTION_ERROR,
				`Tool execution failed: ${(error as Error)?.message}`,
				error,
				data
			)
		}

		// Return result
		return {
			toolCall: {
				name: toolUseBlock.name,
				args: toolInput,
			},
			toolResult,
			usage: {
				promptTokens: data.usage?.input_tokens ?? 0,
				completionTokens: data.usage?.output_tokens ?? 0,
				totalTokens: (data.usage?.input_tokens ?? 0) + (data.usage?.output_tokens ?? 0),
				cachedTokens: data.usage?.cache_read_input_tokens,
			},
			rawResponse: data,
			rawRequest: finalRequestBody,
		}
	}
}

/**
 * Convert Zod schema to Anthropic tool format
 */
function zodToAnthropicTool(name: string, tool: Tool) {
	return {
		name,
		description: tool.description,
		input_schema: z.toJSONSchema(tool.inputSchema, { target: 'openapi-3.0' }),
	}
}

/**
 * Convert OpenAI-style Message[] into Anthropic's `{ system, messages }` shape.
 *
 * - Leading/interspersed `system` messages are merged into the top-level `system` field
 *   (Anthropic has no `system` role in `messages`).
 * - Assistant `tool_calls` become `tool_use` content blocks.
 * - `tool` result messages become `tool_result` content blocks. Consecutive tool
 *   results are merged into a single `user` message, since Anthropic expects all
 *   tool results for one assistant turn to be delivered together.
 */
function toAnthropicMessages(messages: Message[]): {
	system?: string
	messages: Record<string, unknown>[]
} {
	const systemParts: string[] = []
	const result: Record<string, unknown>[] = []

	for (const message of messages) {
		if (message.role === 'system') {
			if (message.content) systemParts.push(message.content)
			continue
		}

		if (message.role === 'tool') {
			const block = {
				type: 'tool_result',
				tool_use_id: message.tool_call_id,
				content: message.content ?? '',
			}
			const last = result[result.length - 1]
			if (last?.role === 'user' && Array.isArray(last.content)) {
				;(last.content as unknown[]).push(block)
			} else {
				result.push({ role: 'user', content: [block] })
			}
			continue
		}

		if (message.role === 'assistant') {
			const content: Record<string, unknown>[] = []
			if (message.content) content.push({ type: 'text', text: message.content })
			for (const toolCall of message.tool_calls ?? []) {
				content.push({
					type: 'tool_use',
					id: toolCall.id,
					name: toolCall.function.name,
					input: JSON.parse(toolCall.function.arguments || '{}'),
				})
			}
			result.push({ role: 'assistant', content })
			continue
		}

		// user
		result.push({ role: 'user', content: message.content ?? '' })
	}

	return {
		system: systemParts.length ? systemParts.join('\n\n') : undefined,
		messages: result,
	}
}
