# Contributing

Contributions should preserve the project's narrow invariant: protected
decoded pixels must remain exactly equal to the original plate.

## Setup

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python -m pytest
```

## Pull requests

- Add tests for behavior changes.
- Keep dependencies minimal and cross-platform.
- Do not add automatic mask inference to the core MVP.
- Do not commit images unless their redistribution license is explicit.
- Use program-generated assets for regression fixtures.
- Update `docs/CLAIMS_AND_LIMITATIONS.md` when adding a claim.
- Keep JSON schema changes deliberate and documented.

Bug reports should include image mode, dimensions, mask mode, feather radius,
the failing command, and a minimal synthetic reproduction when possible.
