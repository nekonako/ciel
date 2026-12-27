# Character credits

Bundled puppets in this directory are LangCore-derived characters, converted
from LangCore Live2D Studio packs (`public/characters/ai-*/`, terms declared
in each pack's `LICENSE.md` and in the Studio's `docs/ASSETS_LICENSE.md`)
with `avatar/src/bin/langcore2livliv.rs`. The default model is
`ai-claude.livliv`; swap with `CIEL_MODEL=/path/to/model.livliv`.

LangCore's licensing is dual-scope: Studio code is AGPL-3.0 and the
repository's own artwork is CC BY-NC-ND 4.0, but each character pack declares
its own terms. The packs bundled here follow those declarations, mirrored in
each pack's `model.json` `meta.license`:

## ZipZipPipe packs — author sharing statement

`ai-claude` (default), `ai-claude-work`, `ai-gemini`, `ai-glm`, `ai-gpt`,
`ai-grok`, `ai-hunyuan`, `ai-kimi`, `ai-llama`, `ai-llama-cozy`,
`ai-minimax`, `ai-mistral`, `ai-seed`

- **Character design and illustration**: [ZipZipPipe](https://www.pixiv.net/users/18604994)
  ([Bilibili](https://space.bilibili.com/4168597)).
- The creator states these images are open for sharing and re-creation
  ([BV1bARXBYEZz](https://www.bilibili.com/video/BV1bARXBYEZz/)); this is not
  a standard open license. Use: **personal, non-commercial and with credit**.
  Commercial use of any kind requires the creator's prior written permission.
- Per each pack's `LICENSE.md`, the layered parts are AI-inpainted
  adaptations (Nano Banana 3) of the source illustrations.

## DeepSeek packs — CC BY-NC-SA 4.0

`ai-deepseek`, `ai-deepseek-mini`, `ai-deepseek-memo`

- DeepSeek maid redesign and illustration: **ZipZipPipe**, who declared
  CC BY-NC-SA 4.0 for the DeepSeek design and stated it may not be used
  commercially; the packs share the adaptation layers under the same
  license (share-alike).
- <https://creativecommons.org/licenses/by-nc-sa/4.0/>

## MiMo — CC BY-NC (version unspecified)

`ai-mimo`

- **Character design and illustration**: 甶丶
  ([author post](https://www.bilibili.com/opus/1242097128919007239)); not a
  ZipZipPipe work. The author declared CC BY-NC; keep credit and source,
  no commercial use.

## Trademarks

Product and company names (Claude, DeepSeek, Gemini, GPT, Grok, GLM, Kimi,
Llama, Mistral, MiniMax, Hunyuan, Seed/Seedance, MiMo, …) are trademarks of
their respective owners. These are community fan designs, not official
characters, and imply no affiliation.

The non-AI LangCore packs (`idunn`, `kuroha`, …) stay in `converted/` and are
not bundled here; check their pack `LICENSE.md` before redistributing them.