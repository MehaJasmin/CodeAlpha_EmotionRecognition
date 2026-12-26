# Emotion Recognition from Speech
CodeAlpha Machine Learning Internship

## Objective
Recognise 8 emotions (angry, calm, disgust, fearful, happy, neutral,
sad, surprised) from speech audio using deep learning.

## Dataset
RAVDESS speech audio: 1,440 clips from 24 actors. Each emotion has
192 clips, except neutral with 96.
Licence: CC BY-NC-SA 4.0 (Livingstone and Russo, 2018).
The audio is downloaded by the notebook and is not stored here.

## Preprocessing
- Audio loaded at 22,050 Hz and silence trimmed
- Every clip padded or cut to 3 seconds
- 40 MFCC features per time step (130 time steps)
- Features normalised using training data only

## Data split (by actor)
| Set | Actors | Clips |
|---|---|---|
| Training | 1-18 | 1,080 originals, 3,240 after augmentation |
| Validation | 19-20 | 120 |
| Test | 21-24 | 240 |

No actor appears in more than one set, so the model is tested on
new voices. Augmentation (added noise, higher pitch) was applied
to training data only.

## Models
- **CNN:** three Conv1D layers with batch normalisation, pooling,
  dropout and a dense layer
- **LSTM:** two bidirectional LSTM layers with dropout and a dense layer

Both used the Adam optimiser, batch size 32 and early stopping.

## Results
| Model | Best validation accuracy |
|---|---|
| CNN | 65.8% |
| LSTM | 44.2% |

The CNN was chosen on validation accuracy.
**Test accuracy: 54.17%** (random guessing is about 13%).

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| angry | 0.55 | 0.53 | 0.54 |
| calm | 0.55 | 0.84 | 0.67 |
| disgust | 0.50 | 0.53 | 0.52 |
| fearful | 0.49 | 0.59 | 0.54 |
| happy | 0.33 | 0.16 | 0.21 |
| neutral | 0.55 | 0.69 | 0.61 |
| sad | 0.40 | 0.12 | 0.19 |
| surprised | 0.71 | 0.94 | 0.81 |

## Observations
- Surprised and calm were recognised best.
- Sad and happy were mostly missed. These may sound similar to other
  emotions for these speakers, but this was not tested.
- The CNN overfitted: training accuracy reached about 97% while
  validation accuracy stayed much lower.
- Test accuracy was lower than validation accuracy, which shows that
  results change noticeably between speakers.

## Limitations
- Only 24 actors, speaking English with acted emotions
- Small validation and test groups
- Not suitable for real-world use

## Future work
More datasets (TESS, EMO-DB), stronger augmentation, stronger
regularisation, or a pretrained audio model.

## Files
- Notebook: full code and outputs
- `emotion_recognition_model.keras`: trained CNN
- `normalisation.npz`: mean, standard deviation and emotion labels

## How to run
Open the notebook in Google Colab and run all cells in order.