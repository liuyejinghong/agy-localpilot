# com.localpilot.bridge

Zero-GC local playtest bridge UPM package for Unity 6 (`6000.0+`).

## Design Guarantees
- Wrapped entirely in `#if UNITY_EDITOR || DEVELOPMENT_BUILD` — **0 bytes** code/runtime overhead in Release builds.
- Zero `Mono.Cecil`, zero `ILPostProcessor`, zero third-party JSON dependencies.
- Unix Domain Socket (`/tmp/agy-localpilot-<hash8>.sock`) primary transport with TCP loopback fallback and raw binary JPEG framing (`[uint32_be json_len][uint32_be bin_len][utf8_json][raw_bin]`).
- Discovery file written atomically to `<UnityProject>/Library/LocalPilot/bridge.json`.

## Installation
Add to `Packages/manifest.json`:
```json
"com.localpilot.bridge": "file:<workspace>/agy-localpilot/unity-package/com.localpilot.bridge"
```
Set `LOCALPILOT_DISABLE=1` to suppress auto-bootstrap in PlayMode / Development builds.
