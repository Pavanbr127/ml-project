from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality, okay.', 43, 0.9, 1))
print(p.predict('Decent quality, okay.', 45, 0.9, 1))
print(p.predict('Decent quality, okay.', 46, 0.9, 1))
print(p.predict('Decent quality, okay.', 47, 0.9, 1))
