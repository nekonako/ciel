# ciel ↔ qwen-code hook integration

qwen-code fires native hooks; the avatar's ingest endpoint (`POST /phase` on the
avatar's port, default `8791`) maps them onto the phase contract. No proxy, no
base-URL change, no session files: qwen keeps its own provider config and its
own key.

## Install

Merge the `hooks` block of `settings-hooks.json` into `~/.qwen/settings.json`
(user scope — user-scope hooks need no folder trust):

```sh
python3 - <<'EOF'
import json, os
dst = os.path.expanduser('~/.qwen/settings.json')
cfg = json.load(open(dst)) if os.path.exists(dst) else {}
src = json.load(open(os.path.join(os.path.dirname(__file__) or '.', 'settings-hooks.json')))
cfg.setdefault('hooks', {}).update(src['hooks'])
json.dump(cfg, open(dst, 'w'), indent=2)
print('merged hooks into', dst)
EOF
```

Requirements: the avatar running (`cargo run -p ciel-avatar`). qwen's SSRF
protection allows loopback HTTP hooks by default, so no whitelist or
`allowPrivateNetworkHooks` change is needed.

## Mapping (qwen hook event → phase)

| qwen event | phase |
| --- | --- |
| `SessionStart`, `UserPromptSubmit` | `turn_start` |
| `PreToolUse` | `tool_use{name}` |
| `PostToolUse` | `tool_result{is_error:false}` |
| `PostToolUseFailure` | `tool_result{is_error:true}` |
| `MessageDisplay` | `text` |
| `Stop` | `result{is_error:false}` |
| `StopFailure` | `error{message}` |

Unknown events are ignored — the hook contract is forward-extensible and other
agents post slightly different shapes.

## Uninstall

Delete the `hooks` block from `~/.qwen/settings.json`, or set `"enabled":
false` per hook, or `"disableAllHooks": true` at the top level.

## Notes

- Hook responses are parsed as JSON only when the response
  `Content-Type` is `application/json`; the avatar answers
  `{"continue":true}` with that header.
- Hooks are lifecycle events, not a stream: there are no thinking deltas.
  `MessageDisplay` arrives as debounced cumulative snapshots (~200 ms) and
  maps to `text`.
- `Notification`, `SubagentStart/Stop`, compaction and todo events are not
  mapped yet; adding them is a one-line arm in `hook_to_phase`.
