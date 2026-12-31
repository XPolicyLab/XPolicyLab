"""Single-cell turn encoding and strict delivery on Responses and Messages."""
import base64
import json

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.cell_images import bound_cell_images, forget_assignment_images
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.planning import planning_request
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.cells import PYTHON_CELL


class CellConversation:
    def __init__(self, prompt, model, protocol, effort):
        self.responses = protocol == 'responses'
        self.body = planning_request(prompt, model=model, protocol=protocol, reasoning_effort=effort)
        self.history = self.body['input' if self.responses else 'messages']
        self.seen: set[str] = set()
        self._assignment: dict | None = None
        if self.responses:
            self.body.update(store=False, tools=[{'type': 'function', 'name': 'python', 'description': PYTHON_CELL['description'],
                                     'parameters': PYTHON_CELL['input_schema']}], tool_choice='required', parallel_tool_calls=False)
        else:
            self.body.update(tools=[PYTHON_CELL], tool_choice={'type': 'tool', 'name': 'python', 'disable_parallel_tool_use': True})

    def assign(self, prompt, model, protocol, effort):
        assignment = planning_request(prompt, model=model, protocol=protocol, reasoning_effort=effort)
        if self._assignment is not None:
            forget_assignment_images(self._assignment)
        self._assignment, = assignment['input' if self.responses else 'messages']
        self.history.append(self._assignment)

    def request_body(self) -> dict:
        bound_cell_images(self.history)
        return self.body

    def accept(self, raw: bytes) -> tuple[str, str]:
        payload = json.loads(raw)
        if self.responses:
            if payload.get('status') != 'completed':
                raise ValueError('Incomplete cell response')
            items = payload['output']
            calls = [item for item in items if item['type'] == 'function_call']
        else:
            if payload.get('stop_reason') != 'tool_use':
                raise ValueError('Expected a completed cell tool use')
            items = payload['content']
            calls = [item for item in items if item['type'] == 'tool_use']
        if len(calls) != 1 or calls[0].get('name') != 'python':
            raise ValueError('Expected exactly one python call; nothing executed')
        call = calls[0]
        call_id = call.get('call_id' if self.responses else 'id')
        args = json.loads(call['arguments']) if self.responses else call['input']
        if (not isinstance(call_id, str) or not call_id or call_id in self.seen or not isinstance(args, dict)
                or set(args) != {'code'} or not isinstance(args['code'], str)):
            raise ValueError('Invalid or duplicate cell call; nothing executed')
        self.seen.add(call_id)
        if self.responses:
            for item in items:
                if item['type'] == 'function_call':
                    self.history.append({key: item[key] for key in ('type', 'call_id', 'name', 'arguments')})
                elif item['type'] == 'message' and item.get('role') == 'assistant':
                    text = ''.join(block['text'] for block in item['content'] if block['type'] == 'output_text')
                    if text:
                        message = {'role': 'assistant', 'content': text}
                        if item.get('phase'):
                            message['phase'] = item['phase']
                        self.history.append(message)
        else:
            self.history.append({'role': 'assistant', 'content': items})
        return call_id, args['code']

    def feedback(self, call_id, text, images, ok):
        blocks = [{'type': 'input_text' if self.responses else 'text', 'text': text}]
        for image in images:
            data = base64.b64encode(image.data).decode('ascii')
            blocks.append({'type': 'input_image', 'image_url': f'data:{image.mime_type};base64,{data}'} if self.responses
                          else {'type': 'image', 'source': {'type': 'base64', 'media_type': image.mime_type, 'data': data}})
        self.history.append({'type': 'function_call_output', 'call_id': call_id, 'output': blocks if images else text}
                            if self.responses else {'role': 'user', 'content': [
                                {'type': 'tool_result', 'tool_use_id': call_id, 'content': blocks, 'is_error': not ok}]})
