# Error analysis: fine-tuned PhoBERT on the test set

Model: PhoBERT checkpoint from `reports/phobert.md` (threshold 0.4). Errors listed by
`scripts/error_candidates.py`; the 20 examples below were read by hand and grouped by cause.
`row` = position in `data/raw/test.csv`, `index` = UIT-ViSFD id. Only the labels that differ are shown.

## Overall picture

- 1,091 of 2,224 test comments (49%) have at least one wrong label. Comments average 3 aspect labels, so one
  slip is enough. Per comment: **spurious aspect** in 579, **missed aspect** in 407, **wrong sentiment on a
  detected aspect** in 412.
- **Neutral is the main source of sentiment errors:** 401 of the 475 wrong-sentiment cases (84%) are
  Neutral ↔ Positive/Negative. True polarity flips (Positive ↔ Negative) are only 74.
- The most frequent spurious aspect is **GENERAL** (151 comments). The most often missed are GENERAL (94),
  PERFORMANCE (81) and SER&ACC (81).

## 1. Neutral vs. mild opinion (3 examples)

Hedged wording ("cũng ngang ngửa", "hơi kém chút nhưng ok", "bình thường") sits on the Neutral/Positive
boundary, and annotators are not consistent here either.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 2212 (11110) | 5 | mọi thứ ok.pin cũng ngang ngửa pin mấy hãng androi tầm 3000mah mà sao mấy đứa trẩu chê này chê nọ | BATTERY Positive → Neutral |
| 1946 (10844) | 5 | …pin trâu cảm ứng tốt.vân tay hơi kém chút nhưng mà ok lắm | FEATURES Positive → Neutral |
| 708 (9606) | 3 | …pin sạc nhanh đầy nhưng cũng nhanh hết pin… Nói chung là bình thường so với giá tiền | BATTERY Positive → Neutral; extra GENERAL Neutral |

## 2. Contrast and concession: the sentiment of the other clause leaks (3 examples)

With "nhưng", "chỉ tiếc", "k … bằng … Nhưng", the model sometimes takes the polarity of the dominant clause.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 294 (9192) | 5 | Pin k trâu bằng Note 10+ N9760. Nhưng xài trên 1 ngày là ok rồi. Rất hài lòng. | BATTERY Positive → Negative |
| 1372 (10270) | 5 | Trên cả tuyệt vời… Chỉ tiếc dung lượng bộ nhớ hơi ít mà lại ko hỗ trợ thẻ nhớ ngoài. | STORAGE Negative → Positive |
| 2089 (10987) | 4 | Mới mua thấy 2 loa nghe thích, chơi game mượt nhưng pin kém hơi nhanh. Nói chung dùng vẫn thích | FEATURES Negative → Positive |

Row 2089 also shows a labelling choice the model cannot see: the gold FEATURES label is Negative although the
only feature mentioned (the speakers) is praised.

## 3. Two opinions on one aspect (1 example)

The data (and the model's head) allow one sentiment per aspect. Here the accessory gets a complaint but the
shop gets praise, and both belong to SER&ACC.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 1887 (10785) | 5 | …dây sạc xài hãng báo k hỗ trợ . Ngoài ra rất ok từ máy tới cửa hàng bán máy rất tốt | SER&ACC Negative → Positive |

## 4. Price as value-for-money (3 examples)

"Xứng đáng với giá tiền" is a positive statement about price, but the annotation guideline mostly labels it
Neutral. The model learned the literal reading. Implicit price complaints are missed the other way.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 1299 (10197) | 5 | …nói chung với giá tiền này xài rất đáng. | PRICE Neutral → Positive (and missed SCREEN Positive for "xem phim sắc nét") |
| 1928 (10826) | 5 | …màn hình không tràn viền nhưng lại rất đẹp. Nói chung xứng đáng với giá tiền… | PRICE Neutral → Positive; "không tràn viền" read as SCREEN Negative, gold has DESIGN Positive |
| 1480 (10378) | 1 | Thất vọng khi chọn em A50s, chất lượng tỷ lệ nghịch với giá… | PRICE Negative → Neutral |

## 5. Where GENERAL starts (3 examples)

Closing phrases such as "Rất hài lòng", "Sản phẩm đáp ứng tốt" or a long list of complaints make the model add
GENERAL. Annotators did so in some comments and not in others.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 1894 (10792) | 5 | Máy pin rất trâu…, chiến game rất mượt, camera ổn, nhân viên phục vụ nhiệt tình… Rất hài lòng. | extra GENERAL Positive |
| 2185 (11083) | 5 | …Nhân viên tư vấn tốt, nhiệt tình… Sản phẩm đáp ứng tốt. Chiến mạnh, pin trâu | extra GENERAL Positive |
| 1279 (10177) | 1 | Vân tay quá tệ. Màn hinh tự thoát ra khi xem youtube.khe sim lúc ăn lúc ko.chán | extra GENERAL Negative and SCREEN Negative (gold appears to count the app closing itself as PERFORMANCE) |

## 6. Implicit or rare aspects: STORAGE and SER&ACC (4 examples)

STORAGE has only 91 train mentions. "Báo đầy bộ nhớ" or "Rom 32gb… tải dc mấy ứng dụng" are read as
performance problems. Service is often implied by a repair or warranty story rather than named.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 451 (9349) | 1 | …xài va bốn cái ứng dụng cơ bản mà cứ báo đầy bộ nhớ. Hết bảo hành cứ báo chết main… | missed STORAGE Negative; extra FEATURES Negative |
| 148 (9046) | 4 | Rom 32gb mà mua về chẳng tải dc mấy ứng dụng đã gần đầy r là sao. Phần mềm máy chiếm gần 20gb rồi | STORAGE Negative → PERFORMANCE Negative |
| 1776 (10674) | 1 | …Đem xg tgdđ sửa xong về vẫn lỗi… | missed SER&ACC Negative; extra GENERAL Negative |
| 1764 (10662) | 3 | …Máy mới mua đc nửa năm. K biết h bảo hành ntn đây? Haizz | missed SER&ACC Neutral; extra GENERAL Neutral |

## 7. Misspellings and slang (1 example)

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 1471 (10369) | 2 | …chơi wifi nhà thì ok còn widi ngta thì có cảm nhận dực dực… | FEATURES Negative → Positive ("widi", "dực dực" = laggy wifi elsewhere); missed PERFORMANCE Neutral |

Other comments in the test set use "pin châu" (trâu), "chup hinhf", "hok", "dk". pyvi segments these words
poorly, and PhoBERT rarely saw them in pre-training.

## 8. Probable annotation noise (2 examples)

Some "errors" look like label mistakes, which caps the measurable F1.

| row (index) | ★ | Comment | Gold → Predicted |
|---|---|---|---|
| 2187 (11085) | 5 | Sản phẩm tốt, dung lượng pin lớn dùng đc nhiều ngày, loa nghe to rõ đáp ứng tốt. | gold STORAGE Positive; model says BATTERY Positive ("dung lượng pin" = battery capacity) |
| 1489 (10387) | 5 | …máy cực kỳ mượt mà mở khóa vân tay quá nhanh pin châu lắm cam sau rất đẹp nếu so tâm giá này ăn đứt sam sung | gold SER&ACC Positive, but nothing in the comment is about service or accessories |

## What would help

1. **Neutral handling:** tune thresholds per aspect on dev, or train with label smoothing/focal loss for the
   Neutral class. Sentiment errors are mostly Neutral (84%).
2. **Clause-aware input:** split on "nhưng / chỉ tiếc / tuy nhiên" and add aspect-specific attention (for
   example, one query per aspect instead of the shared [CLS]) to stop polarity leaking across clauses.
3. **Rare aspects:** oversample STORAGE/SER&ACC comments or add a few synonym rules ("bộ nhớ", "rom",
   "bảo hành", "sửa") as features to a reranker.
4. **Text normalization:** a small teencode/diacritics dictionary ("pin châu" → "pin trâu", "hok" → "không",
   "dk" → "được") before segmentation.
5. **Label audit:** look again at examples where the model is confident but disagrees with gold (group 8) before
   reading too much into differences under about 1 F1 point.
