# Pre-registrations

These are the pre-registration documents for the paper's pre-registered tests, copied unchanged from the
project's working repository. Each was written before the runs it governs, and dated addenda and deviations
were appended afterwards. Because they are verbatim, they use the working names of that time and
also contain dated notes about compute logistics.

| File | Governs | Paper |
|---|---|---|
| `qwen_reaction_0.5B.md` | Qwen2.5-0.5B fine-tuned on the reaction world: tests P1–P4 | Table 1, App. B |
| `qwen_reaction_1.5B_3B.md` | The same tests at 1.5B and 3B | Table 1, App. B |
| `weight_decay.md` | Constant-learning-rate weight-decay runs: H1–H4 | App. A.4, App. B |
| `invention.md` | The inventing corpus: toy tests T1–T3, Qwen tests L1–L3, Addenda A–E | Section 5, App. D |

Names used in the documents and in the code:

| Pre-registration | Code and paper |
|---|---|
| world 2 v2, `world2b` | `discovery_distance.reaction.world.ReactionWorld` |
| `world2d`, "v2debut" | `discovery_distance.invention.world.InventingWorld` |
| concept, macro | shortcut |
| held-out class, new class | never-used family (A+B shortcuts, H) |
| arm A0 / A1 / A2 / A3 | corpus `fixed` / `inventing` / `varied` / `inventing2x` |
| cohort D1–D4 | debut batch D1–D4 |
| class bits B_X | bits to propose family X |
