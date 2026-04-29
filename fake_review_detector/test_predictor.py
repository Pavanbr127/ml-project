from backend.predictor import FakeReviewPredictor
p = FakeReviewPredictor(model_dir='models')
print(p.predict('Decent quality for the price, would recommend to a friend.', 20, 0.5, 1))
print(p.predict('BEST PRODUCT EVER AMAZING GREAT GREAT GREAT!!!', 400, 3.8, 0))
print(p.predict('BEST PRODUCT EVER AMAZING GREAT GREAT GREAT!!!', 10, 0.5, 1))
