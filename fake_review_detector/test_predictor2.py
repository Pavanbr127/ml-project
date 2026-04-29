from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality, not the best but okay.', 100, 1.5, 1))
print(p.predict('Amazing product I love it.', 60, 2.0, 0))
