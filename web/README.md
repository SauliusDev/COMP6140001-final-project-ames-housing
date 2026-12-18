# Ames Housing

Run these commands from the repository root with Node 22 and uv installed:

```sh
npm ci --prefix web
npm run build --prefix web
uv run --with-requirements web/requirements.txt python -m uvicorn web.api:app --port 8765
```

Open http://127.0.0.1:8765 after the five models finish training. The API loads the bundled `AmesHousing.csv` and runs the existing Python pipeline once per server process.

For live React edits, keep the API running and start `npm run dev --prefix web` in a second terminal. Open the Vite URL it prints.

The estimate uses seven inputs. The remaining fields use the same medians and modes as Streamlit. The histogram counts sales after outlier removal in $10,000 intervals. Pin an estimate and change one input to compare predictions.

The UI adapts the Solar Tracker project's shadcn/ui Card and Toggle components and slider styles.
