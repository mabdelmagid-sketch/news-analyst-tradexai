# XAI Approaches Comparison Study

## Objective
Test and compare 5 different XAI (Explainable AI) approaches to determine the best method for explaining FinBERT sentiment predictions on financial news.

## Tested Approaches

### 1. **Attention-Based (Last Layer)** ⭐ CURRENT
- **Method:** Extract attention weights from the last transformer layer
- **Process:** 
  - Average attention weights across all attention heads
  - Focus on CLS token attention to all other tokens
  - Map token-level scores to sentences
- **Pros:** Fast, interpretable, leverages model's built-in attention
- **Cons:** May miss information from earlier layers

### 2. **Integrated Gradients**
- **Method:** Gradient-based attribution using path integral from baseline to input
- **Process:**
  - Create baseline (zero embeddings)
  - Interpolate between baseline and input (50 steps)
  - Accumulate gradients along path
  - Attribute prediction to input tokens
- **Pros:** Theoretically grounded, satisfies axioms (sensitivity, implementation invariance)
- **Cons:** Computationally expensive, requires backpropagation

### 3. **Gradient × Input**
- **Method:** Simple gradient-based attribution
- **Process:**
  - Compute gradients of prediction w.r.t. input embeddings
  - Multiply gradients by input embeddings
  - Aggregate across embedding dimensions
- **Pros:** Very fast, easy to implement
- **Cons:** Can be noisy, sensitive to saturation

### 4. **All Layers Attention**
- **Method:** Average attention across ALL transformer layers
- **Process:**
  - Stack attention weights from all 12 layers
  - Average across layers and attention heads
  - Focus on CLS token attention
- **Pros:** Captures information from entire model depth
- **Cons:** Early layers may add noise, slower than single-layer

### 5. **Attention Rollout**
- **Method:** Multiply attention matrices across layers with residual connections
- **Process:**
  - Average attention across heads per layer
  - Add identity matrix (residual connections)
  - Normalize and multiply matrices sequentially
  - Track attention flow through all layers
- **Pros:** Accounts for residual connections, traces full attention path
- **Cons:** Most computationally expensive, complex implementation

## Evaluation Metrics

### 1. **Plausibility** (Primary Metric)
- Measures if explanation aligns with financial sentiment keywords
- Score: 0.0 (contradicts), 0.5 (neutral), 1.0 (supports)
- Keyword-based validation against prediction label

### 2. **Attribution Strength**
- Average score of top-ranked sentence
- Higher = more focused explanations
- Indicates confidence in explanation

### 3. **Success Rate**
- Percentage of articles successfully processed
- Measures robustness and reliability

### 4. **Prediction Confidence**
- Model's confidence in its prediction
- Should be consistent across XAI methods

## Implementation Details

```python
# All methods share common pipeline:
1. Tokenize input text
2. Get model prediction
3. Compute token-level attribution scores
4. Map scores to sentences using NLTK tokenization
5. Rank sentences by score
6. Return top-K explanations
```

## Expected Results

### Hypothesis
**Attention-Based (Last Layer)** will perform best because:
- ✅ Direct interpretability (no gradient approximation)
- ✅ Fast computation (no backpropagation needed)
- ✅ Proven effectiveness for transformer models
- ✅ Lower computational cost for production use

### Alternative Scenarios
- **Integrated Gradients** may win if gradient-based attribution captures subtle patterns attention misses
- **Attention Rollout** may excel if full layer-wise tracking reveals important early-layer patterns
- **All Layers Attention** could be best middle-ground: more information than last-layer, less complex than rollout

## Evaluation Protocol

### Test Set
- 5 sample financial news articles about CIB (Commercial International Bank)
- Mix of positive (BUY) and negative (DON'T BUY) labels
- Real articles from Egyptian stock market

### Metrics Collection
For each approach × article combination:
- Plausibility score (keyword-based)
- Top sentence attribution score
- Prediction confidence
- Processing time
- Success/failure status

### Comparison
- Rank by average plausibility (most important)
- Consider computational cost vs. accuracy trade-off
- Assess practical deployment viability

## Next Steps

1. **Run Evaluation:** Execute all 5 methods on sample articles
2. **Analyze Results:** Compare metrics across approaches
3. **Visualize:** Create comparison charts (plausibility, scores, confidence)
4. **Select Winner:** Choose best approach based on:
   - Highest plausibility
   - Reasonable computational cost
   - Consistent performance
5. **Deploy:** Integrate winning approach into production XAI pipeline

## Code Structure

```python
# XAI Function Template
def xai_method_name(text, model, tokenizer):
    # 1. Tokenize and get inputs
    # 2. Get prediction
    # 3. Compute attribution scores
    # 4. Return tokens, scores, prediction, confidence

# Evaluation Wrapper
def evaluate_xai_approach(text, model, tokenizer, xai_function, name):
    # 1. Get token scores
    # 2. Map to sentences
    # 3. Calculate metrics
    # 4. Return results dict
```

## Benefits of This Study

1. **Evidence-Based Selection:** Data-driven choice of XAI method
2. **Transparency:** Document trade-offs of each approach
3. **Reproducibility:** Clear methodology for future comparisons
4. **Optimization:** Find best balance of accuracy vs. speed
5. **Validation:** Ensure explanations are actually meaningful

## Conclusion

This systematic comparison will determine the optimal XAI approach for financial sentiment analysis, ensuring:
- **Accurate** explanations that align with predictions
- **Efficient** computation for real-time use
- **Interpretable** results for end users
- **Robust** performance across diverse news articles

**Recommendation will be based on empirical results, not assumptions.**
