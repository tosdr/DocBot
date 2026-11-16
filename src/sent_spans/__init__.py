# The comprehensively reviewed services have been double-checked for coverage with these cases, making them
# perfect for evaluation. The other cases will have more true negatives.
TEST_CASE_IDS = [203, 288, 214, 377]

AVOID_CASE_IDS = {
    # The terms for this service are easy to read (not a good fit for quote-based evidence)
    199,
    # Deprecated (but not officially)
    278,
    216,
}

RESULTS_S3_BUCKET = "tosdr-training"
