import { beforeEach, describe, expect, it, vi } from 'vitest'
import * as z from 'zod/v4'

import { AnthropicClient } from './AnthropicClient'
import { InvokeError, InvokeErrorTypes } from './errors'
import { parseLLMConfig } from './index'
import type { LLMConfig, Message, Tool } from './types'

// ---------- Fixtures ----------

function makeClient(overrides: Partial<LLMConfig> = {}) {
	const fetchMock = vi.fn<typeof fetch>()
	const config = parseLLMConfig({
		baseURL: 'http://test.local/v1',
		model: 'claude-sonnet-5',
		apiKey: 'sk-ant-test',
		provider: 'anthropic',
		customFetch: fetchMock,
		...overrides,
	})
	const client = new AnthropicClient(config)
	return { client, fetchMock }
}

function makeTool(): Tool<{ name: string }, string> {
	return {
		description: 'greet',
		inputSchema: z.object({ name: z.string() }),
		execute: vi.fn(async (args) => `hello ${args.name}`),
	}
}

function jsonResponse(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), {
		status,
		headers: { 'Content-Type': 'application/json' },
	})
}

function toolUseBody(toolName: string, input: unknown, stopReason = 'tool_use') {
	return {
		stop_reason: stopReason,
		content: [{ type: 'tool_use', id: 'toolu_1', name: toolName, input }],
		usage: { input_tokens: 10, output_tokens: 5 },
	}
}

function abortError(message = 'aborted'): Error {
	const err = new Error(message)
	err.name = 'AbortError'
	return err
}

function getSentBody(fetchMock: ReturnType<typeof vi.fn>): Record<string, unknown> {
	const init = fetchMock.mock.calls[0][1] as RequestInit
	return JSON.parse(init.body as string)
}

const signal = new AbortController().signal

// ---------- Request construction ----------

describe('AnthropicClient.invoke — request construction', () => {
	let setup: ReturnType<typeof makeClient>
	const tools = { greet: makeTool() }

	beforeEach(() => {
		setup = makeClient()
		setup.fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'world' })))
	})

	it('posts to {baseURL}/messages', async () => {
		await setup.client.invoke([], tools, signal)
		expect(setup.fetchMock.mock.calls[0][0]).toBe('http://test.local/v1/messages')
	})

	it('defaults tool_choice to { type: "any" } when no toolChoiceName is given', async () => {
		await setup.client.invoke([], tools, signal)
		expect(getSentBody(setup.fetchMock).tool_choice).toEqual({ type: 'any' })
	})

	it('uses named tool_choice when toolChoiceName is given', async () => {
		await setup.client.invoke([], tools, signal, { toolChoiceName: 'greet' })
		expect(getSentBody(setup.fetchMock).tool_choice).toEqual({ type: 'tool', name: 'greet' })
	})

	it('falls back to { type: "any" } when disableNamedToolChoice is true', async () => {
		const { client, fetchMock } = makeClient({ disableNamedToolChoice: true })
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'world' })))
		await client.invoke([], tools, signal, { toolChoiceName: 'greet' })
		expect(getSentBody(fetchMock).tool_choice).toEqual({ type: 'any' })
	})

	it('sends x-api-key and anthropic-version headers, not Authorization', async () => {
		await setup.client.invoke([], tools, signal)
		const init = setup.fetchMock.mock.calls[0][1]!
		const headers = init.headers as Record<string, string>
		expect(headers['x-api-key']).toBe('sk-ant-test')
		expect(headers['anthropic-version']).toBeTruthy()
		expect(headers.Authorization).toBeUndefined()
	})

	it('omits x-api-key header when apiKey is empty', async () => {
		const { client, fetchMock } = makeClient({ apiKey: '' })
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'world' })))
		await client.invoke([], tools, signal)
		const init = fetchMock.mock.calls[0][1]!
		expect((init.headers as Record<string, string>)['x-api-key']).toBeUndefined()
	})

	it('sets a default max_tokens (Anthropic requires it)', async () => {
		await setup.client.invoke([], tools, signal)
		expect(getSentBody(setup.fetchMock).max_tokens).toBeGreaterThan(0)
	})

	it('extracts leading system messages into the top-level system field', async () => {
		const messages: Message[] = [
			{ role: 'system', content: 'You are a helpful agent.' },
			{ role: 'user', content: 'Click the button' },
		]
		await setup.client.invoke(messages, tools, signal)
		const body = getSentBody(setup.fetchMock)
		expect(body.system).toBe('You are a helpful agent.')
		expect(body.messages).toEqual([{ role: 'user', content: 'Click the button' }])
	})

	it('converts assistant tool_calls into tool_use content blocks', async () => {
		const messages: Message[] = [
			{
				role: 'assistant',
				content: null,
				tool_calls: [
					{
						id: 'call_1',
						type: 'function',
						function: { name: 'greet', arguments: '{"name":"a"}' },
					},
				],
			},
		]
		await setup.client.invoke(messages, tools, signal)
		const body = getSentBody(setup.fetchMock)
		expect(body.messages).toEqual([
			{
				role: 'assistant',
				content: [{ type: 'tool_use', id: 'call_1', name: 'greet', input: { name: 'a' } }],
			},
		])
	})

	it('merges consecutive tool results into one user message with tool_result blocks', async () => {
		const messages: Message[] = [
			{ role: 'tool', tool_call_id: 'call_1', content: 'result A' },
			{ role: 'tool', tool_call_id: 'call_2', content: 'result B' },
		]
		await setup.client.invoke(messages, tools, signal)
		const body = getSentBody(setup.fetchMock)
		expect(body.messages).toEqual([
			{
				role: 'user',
				content: [
					{ type: 'tool_result', tool_use_id: 'call_1', content: 'result A' },
					{ type: 'tool_result', tool_use_id: 'call_2', content: 'result B' },
				],
			},
		])
	})

	it('applies transformRequestBody (in-place form, returns undefined)', async () => {
		const { client, fetchMock } = makeClient({
			transformRequestBody: (body) => {
				body.custom_flag = 42
				return undefined
			},
		})
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'world' })))
		await client.invoke([], tools, signal)
		expect(getSentBody(fetchMock).custom_flag).toBe(42)
	})

	it('applies transformRequestBody (returning a new object)', async () => {
		const { client, fetchMock } = makeClient({
			transformRequestBody: () => ({ replaced: true }),
		})
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'world' })))
		await client.invoke([], tools, signal)
		expect(getSentBody(fetchMock)).toEqual({ replaced: true })
	})

	it('wraps transformRequestBody throws as CONFIG_ERROR', async () => {
		const { client } = makeClient({
			transformRequestBody: () => {
				throw new Error('bad transform')
			},
		})
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			name: 'InvokeError',
			type: InvokeErrorTypes.CONFIG_ERROR,
		})
	})
})

// ---------- Success path ----------

describe('AnthropicClient.invoke — success', () => {
	it('returns toolCall, toolResult and usage', async () => {
		const { client, fetchMock } = makeClient()
		const tool = makeTool()
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'Alice' })))

		const result = await client.invoke([], { greet: tool }, signal)

		expect(result.toolCall).toEqual({ name: 'greet', args: { name: 'Alice' } })
		expect(result.toolResult).toBe('hello Alice')
		expect(result.usage).toEqual({
			promptTokens: 10,
			completionTokens: 5,
			totalTokens: 15,
			cachedTokens: undefined,
		})
		expect(tool.execute).toHaveBeenCalledWith({ name: 'Alice' })
	})

	it('accepts stop_reason="end_turn" alongside a tool_use block', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'Bob' }, 'end_turn')))
		const result = await client.invoke([], { greet: makeTool() }, signal)
		expect(result.toolResult).toBe('hello Bob')
	})

	it('reports cache_read_input_tokens as cachedTokens', async () => {
		const { client, fetchMock } = makeClient()
		const body = toolUseBody('greet', { name: 'Alice' }) as any
		body.usage.cache_read_input_tokens = 3
		fetchMock.mockResolvedValue(jsonResponse(body))
		const result = await client.invoke([], { greet: makeTool() }, signal)
		expect(result.usage.cachedTokens).toBe(3)
	})
})

// ---------- HTTP errors ----------

describe('AnthropicClient.invoke — HTTP errors', () => {
	const tools = { greet: makeTool() }

	it.each([
		[401, InvokeErrorTypes.AUTH_ERROR],
		[403, InvokeErrorTypes.AUTH_ERROR],
		[429, InvokeErrorTypes.RATE_LIMIT],
		[500, InvokeErrorTypes.SERVER_ERROR],
		[529, InvokeErrorTypes.SERVER_ERROR], // Anthropic "overloaded"
		[418, InvokeErrorTypes.UNKNOWN],
	])('maps status %i to %s', async (status, type) => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse({ error: { message: 'nope' } }, status))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			name: 'InvokeError',
			type,
		})
	})

	it('falls back to statusText when body has no error.message', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(
			new Response('not json', { status: 500, statusText: 'Internal Boom' })
		)
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.SERVER_ERROR,
			message: expect.stringContaining('Internal Boom'),
		})
	})
})

// ---------- Response anomalies ----------

describe('AnthropicClient.invoke — response anomalies', () => {
	const tools = { greet: makeTool() }

	it('throws CONTEXT_LENGTH on stop_reason="max_tokens"', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse({ stop_reason: 'max_tokens', content: [] }))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.CONTEXT_LENGTH,
		})
	})

	it('throws CONTENT_FILTER on stop_reason="refusal"', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse({ stop_reason: 'refusal', content: [] }))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.CONTENT_FILTER,
		})
	})

	it('throws INVALID_SCHEMA on an unrecognized stop_reason', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse({ stop_reason: 'weird', content: [] }))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.INVALID_SCHEMA,
		})
	})

	it('throws NO_TOOL_CALL when content has no tool_use block', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(
			jsonResponse({ stop_reason: 'end_turn', content: [{ type: 'text', text: 'hi' }] })
		)
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.NO_TOOL_CALL,
		})
	})

	it('throws INVALID_TOOL_ARGS when args fail Zod validation', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 123 })))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.INVALID_TOOL_ARGS,
		})
	})

	it('throws UNKNOWN when model calls a tool that does not exist', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('mystery', { name: 'x' })))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.UNKNOWN,
			message: expect.stringContaining('mystery'),
		})
	})

	it('wraps tool.execute failures as TOOL_EXECUTION_ERROR', async () => {
		const { client, fetchMock } = makeClient()
		const tool: Tool<{ name: string }, string> = {
			inputSchema: z.object({ name: z.string() }),
			execute: vi.fn(async () => {
				throw new Error('downstream blew up')
			}),
		}
		fetchMock.mockResolvedValue(jsonResponse(toolUseBody('greet', { name: 'x' })))
		await expect(client.invoke([], { greet: tool }, signal)).rejects.toMatchObject({
			type: InvokeErrorTypes.TOOL_EXECUTION_ERROR,
			message: expect.stringContaining('downstream blew up'),
		})
	})
})

// ---------- Abort handling ----------

describe('AnthropicClient.invoke — abort', () => {
	const tools = { greet: makeTool() }

	it('throws AbortError immediately when signal is already aborted', async () => {
		const { client, fetchMock } = makeClient()
		const controller = new AbortController()
		controller.abort()

		await expect(client.invoke([], tools, controller.signal)).rejects.toMatchObject({
			name: 'AbortError',
		})
		expect(fetchMock).not.toHaveBeenCalled()
	})

	it('propagates AbortError thrown by fetch (does NOT wrap as NETWORK_ERROR)', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockRejectedValue(abortError())

		const err = await client.invoke([], tools, signal).catch((e) => e)
		expect(err).not.toBeInstanceOf(InvokeError)
		expect(err.name).toBe('AbortError')
	})

	it('still wraps non-Abort fetch errors as NETWORK_ERROR', async () => {
		const { client, fetchMock } = makeClient()
		fetchMock.mockRejectedValue(new TypeError('ECONNREFUSED'))
		await expect(client.invoke([], tools, signal)).rejects.toMatchObject({
			name: 'InvokeError',
			type: InvokeErrorTypes.NETWORK_ERROR,
		})
	})
})
