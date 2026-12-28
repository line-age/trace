"""Text extraction from scanned maps: the whole-map text method of the research phase (quality and fast mode;
lineage-tracing-models/experiments/preprocessing fastmap.py, fastocr.py, text5.py, text4lex.py - code unchanged).

  pages.py      page variants the OCR reads (the text preprocessing)
  ocr.py        PP-OCR detection + recognition passes
  doctr_model.py  optional docTR pass
  objects.py    readings -> label objects (clustering, voting, gazetteer, number rules)
  gazetteer.py  US places / counties / states near a point
  recipes.py    which passes for which kind of sheet
"""
