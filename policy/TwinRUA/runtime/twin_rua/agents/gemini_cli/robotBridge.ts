// Compatibility hook for the Gemini ACP loop; never infer identity from arguments.
import type { DiscoveredMCPTool, ToolResult } from '@google/gemini-cli-core';
import type { Part } from '@google/genai';

class RobotToolError extends Error {
  readonly images: Part[];

  constructor(message: string, parts: Part[]) {
    super(message);
    this.images = parts.filter((part) => part.inlineData !== undefined);
  }
}

export function robotToolErrorParts(error: Error, name: string, callId: string): Part[] | undefined {
  if (!(error instanceof RobotToolError)) return undefined;
  return [{ functionResponse: { id: callId, name, response: { error: error.message } } },
    ...error.images];
}

export async function callRobotTool(
  tool: DiscoveredMCPTool,
  args: Record<string, unknown>,
  callId: string,
  signal: AbortSignal,
): Promise<ToolResult> {
  const url = process.env['TWIN_RUA_MCP_URL'];
  const authorization = process.env['TWIN_RUA_MCP_AUTH'];
  if (!url || !authorization || !callId) {
    throw new Error('Robot bridge requires its endpoint, authorization and explicit call ID');
  }
  const parsed = new URL(url);
  if (parsed.protocol !== 'http:' || parsed.hostname !== '127.0.0.1') {
    throw new Error('Robot bridge endpoint must be an owned loopback server');
  }
  const response = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json', Accept: 'application/json', Authorization: authorization,
      'X-Twin-Rua-Bridge': 'twin-rua-gemini-acp-call-id-v2',
    },
    body: JSON.stringify({
      jsonrpc: '2.0', id: callId, method: 'tools/call',
      params: { name: tool.serverToolName, arguments: args, _meta: { 'twin_rua/call_id': callId } },
    }),
    signal,
  });
  if (!response.ok) throw new Error(`Robot MCP HTTP ${response.status}`);
  const envelope = await response.json();
  if (envelope.jsonrpc !== '2.0' || envelope.id !== callId || envelope.error) {
    throw new Error('Robot MCP returned an invalid or failed response');
  }
  const result = envelope.result;
  if (!result || !Array.isArray(result.content)) throw new Error('Robot MCP omitted content');
  const parts: Part[] = [];
  const display: string[] = [];
  for (const block of result.content) {
    if (block.type === 'text' && typeof block.text === 'string') {
      parts.push({ text: block.text });
      display.push(block.text);
    } else if (block.type === 'image' && typeof block.data === 'string'
        && typeof block.mimeType === 'string' && block.mimeType.startsWith('image/')) {
      parts.push({ inlineData: { mimeType: block.mimeType, data: block.data } });
    } else {
      throw new Error('Unsupported robot MCP result block');
    }
  }
  // Preserve native failed-call history and ACP status, including observations
  // from partially completed jobs. Never retry an uncertain physical invocation.
  if (result.isError) throw new RobotToolError(display.join('\n') || 'Robot tool failed', parts);
  return { llmContent: parts, returnDisplay: display.join('\n') };
}
