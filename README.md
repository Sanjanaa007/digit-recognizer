<h1 align="center">♡ digit recognizer ♡</h1>

<p align="center">
  draw a number. a tiny CNN guesses it in real time.
</p>

<p align="center">
  <img src="screenshot(2).png" width="600" alt="demo">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10-ff8cc0?style=flat-square">
  <img src="https://img.shields.io/badge/tensorflow-keras-ff4f9a?style=flat-square">
  <img src="https://img.shields.io/badge/flask-web-ffb6d5?style=flat-square">
  <img src="https://img.shields.io/badge/accuracy-~99%25-ff4f9a?style=flat-square">
</p>

---

## ✿ what it does

- trains a CNN on MNIST (~99% test accuracy)
- canvas in the browser, predicts as you draw
- shows confidence for every digit 0-9
- MNIST-style preprocessing (crop, scale, center) so real drawings work

## ✿ run it

```bash
git clone https://github.com/Sanjanaa007/digit-recognizer.git
cd digit-recognizer
pip install -r requirements.txt
python app.py
```

open `http://127.0.0.1:5000` and start drawing.

want to retrain? `python train.py`

## ✿ how it works

```
canvas → crop + center to 28x28 → Flask /predict → CNN → probabilities → UI
```

| part | file |
|---|---|
| model training | `train.py` |
| backend | `app.py` |
| frontend | `templates/index.html` |

## ✿ model

2 conv layers + maxpool, dropout, softmax. trained with light augmentation (shift, rotate, zoom) because hand-drawn digits are messier than MNIST.

---

<p align="center">made with Sanjana Karthikeyan </p>
