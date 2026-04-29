from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality, okay.', 80, 1.2, 1))
print(p.predict('Decent quality, okay.', 85, 1.3, 1))
print(p.predict('Decent quality, okay.', 90, 1.4, 1))
print(p.predict('Decent quality, okay.', 95, 1.5, 1))
