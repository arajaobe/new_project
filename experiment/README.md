*This project has been created as part of the 42 curriculum by arajaobe.*

# Call Me Maybe

## Description

Call Me Maybe is a function-calling system built around the provided Qwen/Qwen3-0.6B model and constrained decoding.

The goal is to transform natural-language requests into structured function calls while guaranteeing valid JSON output and schema compliance.


## Instructions

### Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- Internet access and disk space for the first download of the model

## Installation

### Standard installation

From the project root, install the dependencies:

```bash
make install
```
or

```bash
uv sync
```

This runs `uv sync` in `llm_sdk/` and creates the virtual environment at
`llm_sdk/.venv`.


### Installation in Goinfre

For 42 environments with limited home-directory storage:

```bash
export UV_CACHE_DIR="/goinfre/arajaobe/.cache/uv"
export HF_HOME="/goinfre/arajaobe/.huggingface"
export TMPDIR="/goinfre/arajaobe/tmp"

mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
```

Save the script in a file  as .sh ,then execute it by adding "source" before the file name in a terminal.

Then install normally.


This stores:

- uv cache in Goinfre
- HuggingFace model cache in Goinfre
- temporary files in Goinfre

## Usage

```bash
uv run python -m src
```

Custom paths:

```bash
uv run python -m src     --functions_definition data/input/functions_definition.json     --input data/input/function_calling_tests.json     --output data/output/function_calling_results.json
```

The program loads `Qwen/Qwen3-0.6B` on the CPU once per run and reuses it for
all prompts.

## Algorithm Explanation

The project implements token-level constrained decoding.

1. Build a context from function descriptions and the user prompt.
2. Tokenize all valid function names.
3. Generate one token at a time.
4. Obtain model logits.
5. Keep only logits corresponding to valid continuations.
6. Set all invalid logits to negative infinity.
7. Select the highest-scoring valid token.
8. Repeat until a complete valid sequence is generated.
9. Extract and validate parameters.
10. Produce valid JSON output.

Parameter extraction uses schema choices when they are provided. Otherwise,
it derives candidates from quoted text, numbers, and words in the request;
boolean parameters use boolean candidates. Constrained decoding selects among
the candidates, and type, required parameter keys, and enum/value constraints
are validated before the result is serialized.

## Design Decisions

- **Local model:** The Hugging Face `Qwen/Qwen3-0.6B` model is used through a
  small SDK wrapper. It is initialized once and reused for the input set.
- **Constrained function names:** Decoding only permits tokens that continue
  a defined function name, preventing arbitrary names from being generated.
- **Schema validation:** Pydantic validates definition structure; call
  validation checks parameter keys, types, and allowed values.
- **Unique names:** Definitions with duplicate function names are rejected
  because names are used as identifiers during selection.
- **Fallbacks:** When extraction finds no candidate for a parameter, a
  type-appropriate default or the first schema choice is used. This keeps
  output structurally valid but may not represent the user's intent.
- **Startup interruption:** Heavy model imports are deferred until startup,
  allowing an interrupt during model import or loading to be reported without
  a traceback.
- The model is initialized once and reused.

## Performance Analysis

- Single model load.
- Deterministic argmax decoding.
- Valid JSON generation.
- Schema validation for every function call.
- Designed to process the provided prompt set within the project limits.

The model is loaded once per program run, avoiding repeated initialization for
each prompt. Constrained decoding makes multiple model calls—one per generated
token—so generation speed depends primarily on model inference and the number
of tokens needed to select a function or value. The current program runs the
model on the CPU; no measured latency or accuracy benchmark is included.

Greedy selection is deterministic for the same model and inputs. Schema
constraints improve structural reliability, but they do not guarantee that
the selected function or extracted values match the user's intent. The
rule-based candidate extraction and fallback values are intentionally simple;
ambiguous or unsupported requests may produce a valid but semantically
incorrect call. Per-prompt processing errors are reported to stderr and
represented by an empty function name and parameter mapping in the results.

## Challenges Faced

- Understanding tokenizer behaviour.
- Decoding multi-token function names.
- Building prefix-based constrained decoding.
- Ensuring schema compliance.
- Handling malformed input files gracefully.

## Testing Strategy

The implementation was tested with:

- arithmetic prompts
- string manipulation prompts
- regex replacement prompts
- malformed JSON files
- missing input files
- enum-restricted values
- boolean parameters
- integer parameters
- decimal values

## Example

Input:

```text
What is the sum of 2 and 3?
```

Output:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

## Resources

- [Python documentation](https://docs.python.org/3/)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [PyTorch documentation](https://pytorch.org/docs/stable/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)

## AI Usage

AI was used for architecture discussions, constrained decoding design, schema validation discussions, testing ideas, debugging guidance, and documentation drafting. All generated suggestions were reviewed, tested, and understood before being incorporated.
