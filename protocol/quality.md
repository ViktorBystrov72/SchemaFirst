# Reference checks and output identity

[Generation](../code/cases.py) reads `data/requests.jsonl`. [Scoring](../code/quality.py) also reads `data/answers.jsonl` and checks that group IDs agree with the requests. Both files have [pinned hashes](../input/README.md). The experiment never executes generated functions or SQL.

## Prompts and structural proposals

Pass the same user content to each model's chat template, request no thinking where supported and fix the date to 29 December 2026. Preserve the original messages, including extra system context in 11 BFCL cases. Each of 400 Simple Python and 258 Live Simple cases supplies one function. Ask for a single JSON object with `name` and `arguments`, without tool tags.

For BFCL, H proposes the function name and the opening of the arguments object. S adds the first required key in property order, falling back to the first property. Append a colon. For strings, arrays and objects also append a space and an opening delimiter. With no properties, both propose a complete call with empty arguments. Encode both strings for either method. Use the common token prefix for H because a boundary token may join quotation marks to the key. Clip both proposals to the [block width](measurement.md), including the anchor.

Each graph or SQL suite has one fixed S string. The plain-text graph prefix guesses vertex A, which comes first in 16 of 48 inputs. Both SQL suites suggest `shipment_id, city, weight`. This order is requested in all 48 fixed projections and 12 of 48 variable ones. Skip S or H and use DFlash if the target's first ID differs from the proposed anchor.

For graphs and SQL the wrong proposal R uses the actual anchor followed by the smallest EOS ID and the rest of S after its first candidate. Count an actual acceptance of this EOS. A terminal anchor ends the trial immediately.

## Completion and matching

Keep every assignment in the denominator. A terminal ID, even in the last slot, sets `done`. The output budget is 96 tokens for tools and SQL and 256 for graphs. An unfinished output fails every quality criterion, as does a terminal ID alone.

1. Compare exact ID sequences including EOS within a tokenizer.
2. Remove only the final stop ID for decoding. Compare the resulting texts exactly. Parsing may ignore leading and trailing whitespace.
3. Compare SHA-256 digests of canonical actions with sorted object keys and preserved array order. A tool action is a one-element list containing the call. A graph action uses sorted triples. A SQL action contains the ordered projection, city and threshold. Two missing hashes do not establish action identity. Identical actions can both be wrong.

| Suite | `valid` | `ok` | `strict` |
|---|---|---|---|
| BFCL | Name and arguments match the tested schema rules. | Name and typed values match a permitted reference. | Both checks pass. |
| Graphs | Supported directed weighted graph syntax. | Every triple matches, ignoring order. | Edge order also matches. |
| SQL | Supported SELECT grammar. | Ordered projection, city and threshold match. | Same as `ok`. |

`ordered` records the graph order check. The separate `semantic` diagnostic leaves the three primary scoring fields unchanged.

### Tool calls

Require exactly two keys, a nonempty string `name` and an object `arguments`. Reject extra text, duplicate keys at any depth, nonfinite numbers and strings outside valid UTF-8.

Reference scoring requires all mandatory fields. For each emitted field, require a list of permitted values and an exact typed match. A missing reference field must be optional with an empty string among its alternatives. Compare types recursively, distinguishing `true`, `1` and `1.0`. Array order matters. Keep cases with empty alternative lists. `semantic` here equals `ok`. This local procedure differs from an official leaderboard evaluation.

Check the schema separately for declared and required keys, types, array items and enumerations. Every object field must be declared. The `number` type accepts integers and floats but excludes booleans. This covers only a subset of JSON Schema.

### Graphs

There are 24 directed paths and 24 cycles. Each group has eight instances apiece with 2, 4 and 7 edges. Vertices are the union of edge endpoints. No isolated vertices occur. Each triple specifies source and destination letters A–Z and a positive integer weight. A repeated directed pair is forbidden even with a new weight. Reverse directions count separately.

- CSV requires the header `source,target,weight`.
- DOT accepts `digraph G` with edges carrying a `weight` attribute.
- XML requires a single `graph` root with `directed="true"` and `edge` children carrying `source`, `target` and `weight`.
- JSON expects `directed` set to `true` and an `edges` array using the same three keys.
- Text accepts one sentence per line, such as `A to B costs 3.`, with an optional period.

Exclude extra fields, separate node declarations and unsupported markup. The semantic check also allows a complete XML document per edge on separate lines or full text sentences separated by whitespace after a period. All fragments must parse. Compare triples with multiplicity, ignoring order.

### SQL

Require a single SELECT over `shipments` with explicit, unaliased column names. The city comparison to a single-quoted string must precede AND and a minimum-weight predicate using `>=`. Require a final semicolon. Keywords and identifiers are case-insensitive. The city value and projection order matter.

The semantic check also accepts swapped predicates, reversed city equality, AS aliases and a matching string literal in place of the city projection. It tests projected values under exact string equality. It says nothing about output names, types, engine-specific collations or executability. Rejection by this limited grammar cannot rule out SQL equivalence in general.
