# Screen2Words keyword labels: accuracy check

Screen2Words captions are turned into labels with keywords (`research/screen2words_keywords.py`). A class needs at least 2 of the 5 captions and a strict lead, otherwise the screen gets no label.

## Checked against MASC hand labels

4,079 Screen2Words screens are also in MASC with a usable hand label (chat, map_place or app_screen). Same Rico id, byte-identical image.

| Rule | Screens labeled | Agrees with MASC | MASC chat/map/app screens wrongly put in social, shopping, article or receipt |
|---|---:|---:|---:|
| Brief's 6 keyword groups only | 28% | 43.4% | 576 |
| + app_screen keywords; app_screen can win and becomes the label | 79% | 91.8% | 219 |
| + app_screen keywords; if app_screen wins, the screen gets no label | 18% | 65.6% | 219 |

MASC has no social, shopping, article or receipt class, so this can't measure those classes' precision directly. It does show how many plain app/chat/map screens leak into them (last column). With app_screen competing, those leaks are:

- `social_meme`: 73 (Home 22, Chat 20, Welcome 17, Login 9, Setting 4, Map 1)
- `shopping_product`: 82 (Home 59, Welcome 11, Menu 4, Map 3, Chat 2, Login 2, Setting 1)
- `article_reading`: 44 (Home 28, Welcome 9, Menu 4, Setting 2, Chat 1)
- `receipt_confirmation`: 20 (Home 12, Welcome 3, Map 2, Setting 2, Login 1)

## Screens available that MASC doesn't already have

After keeping at most 8 screens of a class from any one app:

| Class | Brief's 6 keyword groups only | + app_screen keywords; app_screen can win and becomes the label | + app_screen keywords; if app_screen wins, the screen gets no label |
|---|---:|---:|---:|
| chat | 349 | 328 | 328 |
| social_meme | 611 | 513 | 513 |
| map_place | 368 | 337 | 337 |
| shopping_product | 730 | 699 | 699 |
| article_reading | 594 | 571 | 571 |
| receipt_confirmation | 264 | 252 | 252 |
| app_screen | 0 | 2,112 | 0 |

Keyword labels go in as machine labels (training only). A teammate spot-check of about 30 per class turns checked screens into human labels that can be used for testing.
