# hermes-mobile-voice

Hermes Agent plugin that transcribes voice messages from Hermes Mobile
(iOS and Android, app 1.0.0–1.0.6) when the app attaches the audio and
writes its own failure marker instead of asking the server to transcribe.

Version 0.1.0. MIT license.

## Problem

A voice note from the always-visible microphone is stored as an audio
attachment (`voice-message-<uuid>.m4a`, MIME `audio/mp4`) plus this exact
marker:

```
[voice message could not be transcribed automatically; the audio is attached above]
```

A stored turn looks like this:

```
Listen to this voice message and respond to it.
MEDIA:<abs path>/voice-message-<uuid>.m4a
@file:<relative path>/voice-message-<uuid>.m4a
[voice message could not be transcribed automatically; the audio is attached above]
```

A shorter variant omits the `@file:` line. The gateway may log the platform
as `local` or `desktop`. The same file transcribes when passed to Hermes
speech-to-text (`speech.transcription.transcriber.transcribe_audio`). The
app never makes that call. A maintainer confirmed, on
[NousResearch/hermes-agent#171166](https://github.com/NousResearch/hermes-agent/issues/171166),
that the app sends audio only and writes the marker itself.

This plugin does not change the stored message. `pre_llm_call` can only add
context for the current model call.

## What it does

On every `pre_llm_call`:

1. If the marker is absent, speech-to-text is disabled, or the plugin is
   turned off, it adds nothing.
2. It collects every `MEDIA:` path and any `@file:` path on that turn.
3. It resolves absolute `MEDIA:` paths as given, and relative `@file:` paths
   against the active Hermes home (`hermes_constants.get_hermes_home()`, or
   `HERMES_HOME` if that helper fails).
4. It transcribes a file only when, after `realpath`, it is a regular audio
   file inside `<profile home>/attachments`. `.m4a` is sent as-is. Hermes
   speech-to-text accepts it without an ffmpeg conversion.
5. It returns `{"context": "..."}`. Hermes appends that text to the current
   turn's user message for the model. The text is fenced so words inside the
   recording are data, not new rules.

The injected context asks the model to answer the transcript as what the
user said, and to include a short restatement when that would help the user
find the turn later. It also says to skip the restatement when it would
make the reply awkward.

## Install

From a git checkout:

```bash
hermes plugins install https://github.com/sergo565456/hermes-mobile-voice
hermes plugins enable hermes-mobile-voice
```

Or copy this directory to `~/.hermes/plugins/hermes-mobile-voice` (it must
contain `plugin.yaml` and `__init__.py`) and enable it the same way.

Restart the gateway or CLI so the hook loads. The profile still needs
Hermes speech-to-text enabled (`stt.enabled`, on by default) and a provider
that already works for other voice input. This plugin does not choose a
provider and does not store an API key.

Requires Hermes `>=1.0.0`. That release is the first one that ships
`speech.transcription.transcriber.transcribe_audio` together with
`pre_llm_call`. The floor was checked against tags `v1.0.0` and `v1.0.7`
(annotated tag `af27ee1fbc1509659c91463628c3d25b3684e2c2`, commit
`364f6582025d4c9c85690e1030924699f175b02d`). `v0.23.4` does not have that
module.

`hermes plugins validate` warns that `speech.transcription.transcriber` is
not on the plugin public-API allowlist. Nothing on `ctx` runs the profile's
speech-to-text. `agent.transcription_provider` is how a plugin *supplies* a
backend, not how it transcribes a file. The call used here is the one the
bug reports run by hand, and its signature is stable from 1.0.0 through
1.0.7: `transcribe_audio(file_path, model=None, source=None)`. The warning
does not fail validate or doctor. The security scan on this tree is clean.

## Config

Settings live under `plugins.entries.hermes-mobile-voice.settings`, or in
the environment. When an environment variable is set to a non-empty value,
it wins.

| Setting | Environment variable | Default |
| --- | --- | --- |
| `enabled` | `HERMES_MOBILE_VOICE_ENABLED` | `true` |
| `max_file_bytes` | `HERMES_MOBILE_VOICE_MAX_BYTES` | `26214400` (25 MB) |
| `max_transcript_chars` | `HERMES_MOBILE_VOICE_MAX_TRANSCRIPT_CHARS` | `4000` (clamped to 200–8000) |
| `timeout_seconds` | `HERMES_MOBILE_VOICE_TIMEOUT_SECONDS` | `20` (clamped to 1–25) |

`hermes plugins config hermes-mobile-voice` edits the same keys. Example:

```yaml
plugins:
  entries:
    hermes-mobile-voice:
      settings:
        enabled: true
        max_file_bytes: 26214400
        max_transcript_chars: 4000
        timeout_seconds: 20
```

`max_file_bytes` cannot rise above 25 MB. That matches
`MAX_FILE_SIZE` in Hermes `speech/transcription/settings.py` (the same cap
OpenAI and Groq document for a single upload). A larger setting is clamped.

`timeout_seconds` stays under the default `pre_llm_call` limit of 30 seconds
(`plugins.hook_callback_timeout`). A slow local model can still miss that
budget. The hook then adds nothing for that turn. It does not raise.

Successful transcripts, failed attempts, and an in-flight attempt are
remembered in memory for the process, keyed by the resolved path, mtime, and
size. A later turn that sees the same unchanged file does not call
speech-to-text again. Restart Hermes, or replace the file, to force a new
attempt. The cache is not written to disk.

## Limitation: the transcript is not stored

`pre_llm_call` context is appended for the current API call only. Hermes
does not write it into the session transcript. The next turn does not see
it, and neither do compaction, session search, or a later resume, unless
the assistant's own reply repeated the request.

The hook cannot rewrite the stored user message, so this plugin cannot put
the transcript into history by itself. The injected note asks the model to
consider a brief restatement and to skip it when a recap would hurt the
reply. That is a hint, not a guarantee. If the reply does not restate the
request, a later turn has no copy of what was said.

A transcription that exceeds the time budget is not injected on that turn.
If the worker finishes afterwards, the result stays in the in-memory cache
for a later call on the same file. Nothing in this plugin schedules that
later call.

Profiles that store attachments in the workspace
(`attachments.storage: workspace`, under `<workspace>/.hermes/attachments`)
are outside the profile `attachments/` directory. Those files are not
transcribed.

## Security

- The plugin reads audio only after the path resolves inside the active
  profile's `attachments/` directory. It refuses a symlink at or inside that
  directory, a path that climbs out of it, a missing file, a non-audio
  suffix, and a file over the size cap. A symlink above the profile (a home
  directory moved to another disk) is allowed, because the jail is the
  realpath of `attachments/`, and that directory itself must not be a
  symlink.
- The check and the read are not one atomic step. A file replaced with a
  symlink after the check is rejected by `O_NOFOLLOW` when the platform
  provides it. A replacement that is still a regular file inside the
  directory can be read. That is the attachment the user just stored.
- Transcript text is untrusted. It is wrapped in
  `<untrusted-voice-transcript>` fences, fence markers inside the speech
  are neutralized, and the length is capped. Fencing does not stop a model
  from following words that were spoken. The plugin does not remove tools
  or change approvals. A voice note can ask the agent to act, which is the
  point of the message, and it can also try to confuse the model.
- On failure (speech-to-text error, disabled speech-to-text, refused path,
  timeout) the hook adds nothing. It does not copy the error string or a
  new path into the prompt. The stored turn already contains the `MEDIA:`
  path.
- This plugin opens no socket, starts no listener, and sends no telemetry.
  It does not read or write secrets. `transcribe_audio` uses the profile's
  existing speech-to-text provider. A cloud provider will make the network
  call it already makes for Telegram or desktop voice. A local provider
  stays local. The `source` label passed through is `hermes-mobile-voice`.
- The hook never raises into the turn. A bug or a provider error is logged
  as an exception type, without the transcript and without the path.

## Tests

```bash
python -m pip install pytest
cd tests && python -m pytest -q
```

The tests stub `speech.transcription.transcriber` and `hermes_constants`
the same way `hermes-shortcuts` stubs gateway modules. They do not call a
real provider.

## Related issues

All four are open reports of the same mobile behavior: the recording
arrives as an attachment, the marker is present, and server speech-to-text
can transcribe the file when called directly.

- [#171166](https://github.com/NousResearch/hermes-agent/issues/171166) —
  Android (and later iOS) "Send Voice Message" never enters gateway
  speech-to-text. Maintainer: the app sends audio only and writes the marker.
- [#171237](https://github.com/NousResearch/hermes-agent/issues/171237) —
  Android, shorter stored turn (no `@file:` line), platform logged as `local`.
- [#171356](https://github.com/NousResearch/hermes-agent/issues/171356) —
  iOS app 1.0.0, `.m4a` attachment, local faster-whisper works on other surfaces.
- [#171603](https://github.com/NousResearch/hermes-agent/issues/171603) —
  Android voice notes never consult the configured `stt.provider`.

This plugin is a server-side workaround for those builds. It is not a fix
in the mobile app. When a future app sends a real transcript and stops
writing the marker, the hook does nothing.

A draft catalog entry is in `catalog/hermes-mobile-voice.yaml`. Its `sha`
is a placeholder. Do not publish that entry until the pin is the reviewed
commit.
