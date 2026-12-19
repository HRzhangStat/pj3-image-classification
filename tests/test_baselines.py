"""Check package B baseline feature helpers and parameter accounting."""
import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

spec = importlib.util.spec_from_file_location(
    'pj2_baselines', Path(__file__).resolve().parents[1] / 'experiments/pj2_baselines.py'
)
baselines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baselines)


class BaselineTest(unittest.TestCase):
    def test_hsv_histogram_is_l1_normalised(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[:, :, 1] = 200
        vector = baselines.hsv_histogram(image, 8)
        self.assertEqual(vector.shape, (24,))
        self.assertAlmostEqual(float(vector.sum()), 1.0, places=6)
        self.assertTrue(np.all(vector >= 0))

    def test_empty_descriptors_encode_to_zero_vector(self):
        centers = np.zeros((4, baselines.SIFT_DIM), dtype=np.float32)
        histogram = baselines.encode_descriptors(
            np.zeros((0, baselines.SIFT_DIM), dtype=np.float32), centers
        )
        self.assertEqual(histogram.shape, (4,))
        self.assertEqual(float(histogram.sum()), 0.0)
        self.assertTrue(np.isfinite(histogram).all())

    def test_encoding_assigns_nearest_center(self):
        centers = np.zeros((3, 4), dtype=np.float32)
        centers[1] = 1.0
        descriptors = np.array([[0.9, 0.9, 0.9, 0.9], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
        histogram = baselines.encode_descriptors(descriptors, centers)
        np.testing.assert_allclose(histogram, [0.5, 0.5, 0.0])

    def test_empty_vocabulary_from_no_descriptors(self):
        vocabulary = baselines.fit_vocabulary(np.zeros((0, baselines.SIFT_DIM), dtype=np.float32), 8)
        self.assertEqual(vocabulary.shape, (8, baselines.SIFT_DIM))
        self.assertEqual(float(np.abs(vocabulary).sum()), 0.0)

    def test_sift_on_blank_image_yields_empty_but_typed_descriptors(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        descriptors = baselines.sift_descriptors(image, cv2.SIFT_create())
        self.assertEqual(descriptors.shape[1], baselines.SIFT_DIM)
        self.assertEqual(descriptors.dtype, np.float32)

    def test_parameter_counts_cover_fitted_artifacts(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 6)).astype(np.float32)
        labels = np.array([0, 1] * 20)
        scaler = StandardScaler().fit(features)
        svm = SVC(kernel='rbf', C=1.0, gamma='scale').fit(scaler.transform(features), labels)
        counts = baselines.parameter_counts(scaler, svm, n_train=40, feature_dim=6)
        self.assertEqual(counts['standardizer_mean'], 6)
        self.assertEqual(counts['standardizer_scale'], 6)
        self.assertEqual(counts['support_vectors'], svm.support_vectors_.size)
        self.assertEqual(counts['dual_coefficients'], svm.dual_coef_.size)
        self.assertEqual(counts['intercepts'], svm.intercept_.size)

        knn = KNeighborsClassifier(n_neighbors=3).fit(scaler.transform(features), labels)
        counts = baselines.parameter_counts(
            scaler, knn, centers=np.zeros((4, 6), dtype=np.float32), n_train=40, feature_dim=6
        )
        self.assertEqual(counts['reference_vectors'], 40 * 6)
        self.assertEqual(counts['reference_labels'], 40)
        self.assertEqual(counts['vocabulary_centers'], 4 * 6)


if __name__ == '__main__':
    unittest.main()
