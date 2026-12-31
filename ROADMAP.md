# ROADMAP — ComfyUI-Custom-SPARK

Fork upstream ComfyUI 0.19.3 pro SPARK (GB10) s launcherem, patchi a custom nodes Trellis2 a PrintBase (tisknutelné meshe)

Rozdíl mezi plánem a skutečným stavem k **31. 12. 2026**, ověřeno proti hlavní větvi repa. Co z repa ověřit nejde, je označené „neověřeno“.

## Stav

- Stav: udržované (poslední práce 2026-09, od té doby jen konvence)
- Poslední commit 2026-11-17

## Zbývá

- [ ] Trellis2: v tabulce závislostí chybí `flash_attn`, `xformers`, `o_voxel.tiled_flexible_dual_grid_to_mesh` a část `cumesh.remeshing` (`reconstruct_mesh_dc*`, `remesh_narrow_band_dc_quad`); patche to obcházejí, aktuálnost tabulky neověřena (`zdroj: Prompts/01-FIX-TRELLIS2.md`)
- [ ] Bez vlastních testů pro custom nodes (`zdroj: CLAUDE.md`)

## Poznámky

- Žádný zapsaný plán; `Prompts/01-FIX-TRELLIS2.md` je záznam hotových oprav kompatibility

## Údržba

Po milníku odškrtni hotové, doplň nové a oprav datum. Podrobnosti patří do plánů, tady je jen výtah.
