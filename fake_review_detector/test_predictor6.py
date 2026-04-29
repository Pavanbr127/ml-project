from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality, okay.', 30, 0.5, 1))
print(p.predict('Decent quality, okay.', 40, 0.8, 1))
print(p.predict('Decent quality, okay.', 50, 1.0, 1))
print(p.predict('Decent quality, okay.', 55, 1.1, 1))
