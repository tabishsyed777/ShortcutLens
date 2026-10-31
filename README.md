# ShortcutLens

**Created by Tabish Syed**

ShortcutLens is a small computer-vision robustness lab. It generates simple scenes where an object's background can act as a misleading label clue, trains two models, and tests what happens when that clue changes.

The experiment compares:

- **ERM:** trains on scenes where background color strongly correlates with the object class.
- **Context-randomized:** trains on scenes where background color is independent of the class.

It then measures accuracy on familiar, neutral, and reversed backgrounds, and checks whether changing only the background changes a model's prediction.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the virtual environment with `.venv\Scripts\activate`.

## Explore

1. Choose the training sample count, number of epochs, and random seed.
2. Select **Run experiment**. The app generates the data and trains both models locally.
3. Compare accuracy across the familiar, neutral, and reversed background environments.
4. Review the counterfactual image pairs. Each pair keeps the object fixed and changes its background.
5. Inspect the stop-by-stop? No: inspect the training curves and per-class results in the dashboard.

## Experiment design

Each image contains one of three shapes: a circle, square, or triangle. The class is determined by the shape. In the ERM training set, background colors match the class most of the time. The context-randomized training set uses the same shapes but assigns background colors independently. At evaluation, the app tests a familiar correlation, an independent background, and a reversed correlation.

The counterfactual test renders the same object twice, changing only the background color. ShortcutLens reports the prediction flip rate and change in confidence on the true class. These are diagnostic measures for this controlled toy task, not general guarantees about model behavior.

## What this project does not claim

The scenes are procedurally generated and intentionally simple. Results do not establish robustness on real images or prove that a model uses a particular feature in every setting. ShortcutLens is an educational experiment, not a new robustness method or a deployment safety tool.

## License

Original project code is available under the MIT License.