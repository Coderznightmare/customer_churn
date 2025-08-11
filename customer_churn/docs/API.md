### API Spec

- POST `/predict`
  - Body: JSON feature payload
  - Returns: `{ "prediction": "Yes"|"No", "probability": float, "model_version": str }`

- GET `/health`
  - Returns: `{ "status": "ok"|"loading", "model_version": str|null, "model_path": str|null }`

