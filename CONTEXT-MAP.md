# Context Map

## Contexts

- [Risk](./risk/CONTEXT.md) — ranks assets by realized-risk characteristics for the existing thesis project
- [Returns](./returns/CONTEXT.md) — manages EGX equity price history and the future returns-oriented scoring lifecycle

## Relationships

- **Risk and Returns**: These are independent model contexts. A risk score must not be presented as a return-quality score.
- **Returns → Portfolio Simulator**: No integration exists in this phase; the simulator continues to consume the promoted Risk artifacts.
