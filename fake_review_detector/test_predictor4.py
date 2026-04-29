from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality, okay.', 30, 0.5, 0))
print(p.predict('Decent quality, okay.', 60, 1.0, 0))
print(p.predict('Decent quality, okay.', 80, 1.2, 0))
print(p.predict('Decent quality, okay.', 90, 1.3, 0))
