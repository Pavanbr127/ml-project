from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality, not the best but okay.', 100, 1.5, 1))
print(p.predict('Decent quality, not the best but okay.', 120, 1.8, 1))
print(p.predict('Decent quality, not the best but okay.', 110, 1.7, 1))
print(p.predict('Decent quality, not the best but okay.', 105, 1.6, 1))
