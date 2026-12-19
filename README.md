# EEG insomnia classifier

A small 1D convolutional network that labels sleep signals (EEG, eye, muscle and heart channels) as a normal or an insomnia recording. This was an early student project.

![Training and validation accuracy by epoch](https://github.com/user-attachments/assets/3943ae21-ac9f-484e-bb01-686e5c990e25)

## Read this before using the accuracy

The accuracy does not show that the model can detect insomnia.

- The data is one file per class, and each file looks like one continuous recording. With one recording per class, the model may be learning the difference between two recordings, not between healthy sleep and insomnia.
- Rows are split at random, so samples taken moments apart land in both training and test.
- The model sees one moment at a time, across 24 channels. It does not see how the signal changes over time.

A fair test needs recordings from many people, with each person kept entirely in training or in test, and windows of several seconds as input.

## Run it

```bash
git clone https://github.com/Rania334/EEG_Insomnia_Classifier.git
cd EEG_Insomnia_Classifier
pip install -r requirements.txt
python main.py
```

Settings are in `utils/config.py`.

## Layout

- `data/`: the two recordings, as CSV
- `preprocessing/`: loading and scaling
- `models/`: the network
- `training/`, `evaluation/`: training and testing
- `utils/`: settings and plots
