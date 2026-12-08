// Run one registered Action through OpenCC's actual CodeRunTool.
import { join } from "node:path";

const source = process.env.OPENCC_SRC;
if (!source) throw new Error("OPENCC_SRC is required");
const args = await Bun.stdin.json();
const action = "frame-action";
const { ActionTool } = await import(join(source, "tools/ActionTool/ActionTool.ts"));
const { CodeRunTool } = await import(join(source, "tools/CodeRunTool/CodeRunTool.ts"));
const context = { options: { tools: [ActionTool] }, abortController: new AbortController() };
const allowAction = async (tool: {name: string}, input: {action: string}) =>
  tool.name === ActionTool.name && input.action === action
    ? { behavior: "allow", updatedInput: input }
    : { behavior: "deny", message: "Only the episode frame Action is enabled" };

const { data } = await CodeRunTool.call({
  uses: ["Action"],
  timeoutMs: 20000,
  params: { action, args },
  code: `const r = await $.tool.Action({action: params.action, args: params.args});
if (!r.success) return {error: r.stderr || "Action failed"};
return JSON.parse(r.stdout);`,
}, context, allowAction, {});
if (!data.success || data.toolCalls !== 1) throw new Error(data.error ?? "Unexpected CodeRun result");
console.log(JSON.stringify({ action, run_id: data.runId, result: data.result }));
