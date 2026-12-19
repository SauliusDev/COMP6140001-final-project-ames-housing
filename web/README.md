# Ames Housing

Follow the [dataset instructions](../README.md#run-locally) first. Run these commands from the repository root with Node 22 and uv installed:

```sh
npm ci --prefix web
npm run build --prefix web
uv run --with-requirements web/requirements.txt python ames_price_prediction.py
uv run --with-requirements web/requirements.txt python -m uvicorn web.api:app --port 8765
```

Open http://127.0.0.1:8765. Train once before the first launch. Later launches only need the last command. Repeat training and restart the server if the dataset or training code changes. Only load trusted local joblib files.

For live React edits, keep the API running and start `npm run dev --prefix web` in a second terminal. Open the Vite URL it prints.

The estimate uses the seven inputs on the form. The histogram counts all recorded sales in $10,000 intervals. Pin an estimate and change one input to compare predictions.

The UI adapts the Solar Tracker project's shadcn/ui Card and Toggle components and slider styles.
