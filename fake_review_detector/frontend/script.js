document.addEventListener('DOMContentLoaded', () => {
    const toggleMetadata = document.getElementById('toggleMetadata');
    const metadataSection = document.getElementById('metadataSection');
    const form = document.getElementById('reviewForm');
    const submitBtn = document.getElementById('submitBtn');
    const resultSection = document.getElementById('resultSection');
    
    // Toggle metadata section
    toggleMetadata.addEventListener('click', () => {
        if (metadataSection.style.display === 'none') {
            metadataSection.style.display = 'block';
            toggleMetadata.textContent = '- Hide Reviewer Metadata';
        } else {
            metadataSection.style.display = 'none';
            toggleMetadata.textContent = '+ Add Reviewer Metadata (Optional)';
        }
    });

    // Handle form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const reviewText = document.getElementById('review_text').value;
        const reviewCount = document.getElementById('review_count').value;
        const ratingDeviation = document.getElementById('rating_deviation').value;
        const verifiedPurchase = document.getElementById('verified_purchase').value;

        // Prepare payload
        const payload = {
            review_text: reviewText
        };

        if (reviewCount) payload.review_count = parseInt(reviewCount);
        if (ratingDeviation) payload.rating_deviation = parseFloat(ratingDeviation);
        if (verifiedPurchase) payload.verified_purchase = parseInt(verifiedPurchase);

        // UI Loading state
        submitBtn.disabled = true;
        submitBtn.textContent = 'Analyzing...';
        resultSection.style.display = 'none';

        try {
            const response = await fetch('http://localhost:8080/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'Server error');
            }

            const data = await response.json();
            displayResult(data, reviewText);

        } catch (error) {
            alert('Error: ' + error.message);
        } finally {
            submitBtn.disabled = false;
            submitBtn.textContent = 'Analyze Review';
        }
    });

    function displayResult(data, originalText) {
        const scoreCard = document.getElementById('scoreCard');
        const predictionLabel = document.getElementById('predictionLabel');
        const confidenceScore = document.getElementById('confidenceScore');
        const sentimentValue = document.getElementById('sentimentValue');
        const explanationBox = document.getElementById('explanationBox');
        const explanationText = document.getElementById('explanationText');

        // Update score card
        scoreCard.className = 'score-card ' + (data.is_fake ? 'fake' : 'genuine');
        predictionLabel.textContent = data.prediction;
        confidenceScore.textContent = data.confidence + '%';
        
        // Update sentiment
        sentimentValue.textContent = data.sentiment_score;

        // Update explanation
        if (data.is_fake && data.suspicious_words && data.suspicious_words.length > 0) {
            explanationBox.style.display = 'block';
            
            // Highlight words in original text
            let highlightedText = originalText;
            data.suspicious_words.forEach(word => {
                const regex = new RegExp(`\\b${word}\\b`, 'gi');
                highlightedText = highlightedText.replace(regex, `<span class="word-highlight">$&</span>`);
            });
            
            explanationText.innerHTML = `Found suspicious/repetitive words: ${data.suspicious_words.map(w => `<span class="word-highlight">${w}</span>`).join(' ')}<br><br><strong>Analyzed Text:</strong><br>${highlightedText}`;
        } else {
            explanationBox.style.display = 'none';
        }

        // Show result section
        resultSection.style.display = 'block';
        
        // Scroll to result
        resultSection.scrollIntoView({ behavior: 'smooth' });
    }
});
