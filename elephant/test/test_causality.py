# -*- coding: utf-8 -*-
"""
Unit tests for the causality module.

:copyright: Copyright 2014-2026 by the Elephant team, see `doc/authors.rst`.
:license: Modified BSD, see LICENSE.txt for details.
"""
from __future__ import division, print_function

import unittest
from unittest.mock import patch

import numpy as np
import quantities as pq
from neo.core import AnalogSignal
from numpy.testing import assert_array_almost_equal

from elephant.spectral import multitaper_cross_spectrum, multitaper_coherence
import elephant.causality.granger
from elephant.datasets import (generate_pairwise_granger_ground_truth,
                               generate_conditional_granger_ground_truth)


class PairwiseGrangerTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(1)
        cls.ground_truth = generate_pairwise_granger_ground_truth()

    def setUp(self):
        # Generate a smaller random dataset for tests other than ground truth,
        # using a different seed than in the ground truth - the convergence
        # should not depend on the seed.
        np.random.seed(10)
        self.signal = generate_pairwise_granger_ground_truth(length_2d=1000)

        # Estimate Granger causality
        self.causality = elephant.causality.granger.pairwise_granger(
            self.signal, max_order=10,
            information_criterion='bic')

    def test_analog_signal_input(self):
        """
        Check if analog signal input result matches an otherwise identical 2D
        numpy array input result.
        """
        analog_signal = AnalogSignal(self.signal, units='V',
                                     sampling_rate=1*pq.Hz)
        analog_signal_causality = \
            elephant.causality.granger.pairwise_granger(
                analog_signal, max_order=10,
                information_criterion='bic')
        self.assertEqual(analog_signal_causality.directional_causality_x_y,
                         self.causality.directional_causality_x_y)
        self.assertEqual(analog_signal_causality.directional_causality_y_x,
                         self.causality.directional_causality_y_x)
        self.assertEqual(analog_signal_causality.instantaneous_causality,
                         self.causality.instantaneous_causality)
        self.assertEqual(analog_signal_causality.total_interdependence,
                         self.causality.total_interdependence)

    def test_aic(self):
        identity_matrix = np.eye(2, 2)
        self.assertEqual(elephant.causality.granger._aic(
            identity_matrix, order=2, dimension=2, length=2
        ), 8.0)

    def test_bic(self):
        identity_matrix = np.eye(2, 2)
        assert_array_almost_equal(elephant.causality.granger._bic(
            identity_matrix, order=2, dimension=2, length=2
        ), 5.54517744, decimal=8)

    def test_lag_covariances_error(self):
        """
        Check that if a signal length is shorter than the set max_lag, a
        ValueError is raised.
        """
        short_signals = np.array([[1, 2], [3, 4]])
        self.assertRaises(ValueError,
                          elephant.causality.granger._lag_covariances,
                          short_signals, dimension=2, max_lag=3)

    def test_pairwise_granger_error_null_signals(self):
        null_signals = np.array([[0, 0], [0, 0]])
        self.assertRaises(ValueError,
                          elephant.causality.granger.pairwise_granger,
                          null_signals, max_order=2)

    def test_pairwise_granger_identical_signal(self):
        same_signal = np.hstack([self.signal[:, 0, np.newaxis],
                                 self.signal[:, 0, np.newaxis]])
        self.assertRaises(ValueError,
                          elephant.causality.granger.pairwise_granger,
                          signals=same_signal, max_order=2)

    def test_pairwise_granger_error_1d_array(self):
        array_1d = np.ones(10, dtype=np.float32)
        self.assertRaises(ValueError,
                          elephant.causality.granger.pairwise_granger,
                          array_1d, max_order=2)

    def test_result_namedtuple(self):
        """
        Check if the result of pairwise_granger is in the form of namedtuple.
        """
        # Import the namedtuple class for the result formatting
        from elephant.causality.granger import Causality

        # Check that the output matches the class
        self.assertIsInstance(self.causality, Causality)

    def test_result_directional_causalities_not_negative(self):
        """
        The directional causalities should never be negative.
        """
        self.assertTrue(self.causality.directional_causality_x_y >= 0)
        self.assertTrue(self.causality.directional_causality_y_x >= 0)

    def test_result_instantaneous_causality_not_negative(self):
        """
        The time-series granger instantaneous causality should never assume
        negative values.
        """
        self.assertTrue(self.causality.instantaneous_causality >= 0)

    def test_total_channel_interdependence_equals_sum_of_other_three(self):
        """
        Test if total interdependence is equal to the sum of the other three
        measures. It should be equal. In this test, however, almost equality
        is asserted due to a loss of significance with larger datasets.
        """
        causality_sum = self.causality.directional_causality_x_y \
            + self.causality.directional_causality_y_x \
            + self.causality.instantaneous_causality
        assert_array_almost_equal(self.causality.total_interdependence,
                                  causality_sum, decimal=2)

    def test_all_four_result_values_are_floats(self):
        self.assertIsInstance(self.causality.directional_causality_x_y,
                              float)
        self.assertIsInstance(self.causality.directional_causality_y_x,
                              float)
        self.assertIsInstance(self.causality.instantaneous_causality,
                              float)
        self.assertIsInstance(self.causality.total_interdependence, float)

    def test_ground_truth_vector_autoregressive_model(self):
        """
        Test the output of _optimal_vector_arm against the output of R vars
        generated using VAR(t(signal), lag.max=10, ic='AIC').
        """
        # First equation coefficients from R vars
        first_y1_l1 = 0.8947573989
        first_y2_l1 = -0.0003449514
        first_y1_l2 = -0.4934377020
        first_y2_l2 = -0.0018548490

        # Second equation coefficients from R vars
        second_y1_l1 = 9.009503e-01
        second_y2_l1 = -8.124731e-01
        second_y1_l2 = -1.871460e-01
        second_y2_l2 = -5.012730e-01

        coefficients, _, _ = elephant.causality.granger._optimal_vector_arm(
            self.ground_truth.T, dimension=2, max_order=10,
            information_criterion='aic')

        # Arrange the ground truth values in the same shape as coefficients
        ground_truth_coefficients = np.asarray(
            [[[first_y1_l1, first_y2_l1],
              [second_y1_l1, second_y2_l1]],
             [[first_y1_l2, first_y2_l2],
              [second_y1_l2, second_y2_l2]]]
        )

        assert_array_almost_equal(coefficients, ground_truth_coefficients,
                                  decimal=4)

    def test_wrong_kwarg_optimal_vector_arm(self):
        wrong_ic_criterion = 'cic'

        self.assertRaises(ValueError,
                          elephant.causality.granger._optimal_vector_arm,
                          self.ground_truth.T, 2, 10, wrong_ic_criterion)


class ConditionalGrangerTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(1)
        cls.ground_truth = generate_conditional_granger_ground_truth()

    def setUp(self):
        # Generate a smaller random dataset for tests other than ground truth,
        # using a different seed than in the ground truth - the convergence
        # should not depend on the seed.
        np.random.seed(10)
        self.signal = generate_conditional_granger_ground_truth(length_2d=1000)

        # Generate a small dataset for containing both direct and indirect
        # causality.
        self.non_zero_signal = generate_conditional_granger_ground_truth(
            length_2d=1000, causality_type="both")
        # Estimate Granger causality
        self.conditional_causality = elephant.causality.granger.\
            conditional_granger(self.signal, max_order=10,
                                information_criterion='bic')

    def test_result_is_float(self):
        self.assertIsInstance(self.conditional_causality, float)

    def test_ground_truth_zero_value_conditional_causality(self):
        self.assertEqual(elephant.causality.granger.conditional_granger(
            self.ground_truth, 10, 'bic'), 0.0)

    def test_ground_truth_zero_value_conditional_causality_anasig(self):
        signals = AnalogSignal(self.ground_truth, sampling_rate=1*pq.Hz,
                               units='V')
        self.assertEqual(elephant.causality.granger.conditional_granger(
            signals, 10, 'bic'), 0.0)

    def test_non_zero_conditional_causality(self):
        self.assertGreater(elephant.causality.granger.conditional_granger(
            self.non_zero_signal, 10, 'bic'), 0.0)

    def test_conditional_causality_wrong_input_shape(self):
        signals = np.random.normal(0, 1, (4, 10, 1))

        self.assertRaises(ValueError,
                          elephant.causality.granger.conditional_granger,
                          signals, 10, 'bic')


class PairwiseSpectralGrangerTestCase(unittest.TestCase):
    def test_upper_cholesky_right_covariance_convention(self):
        """The Wilson initial factor is upper triangular and A @ A.H = B."""
        expected_factor = np.array([[1.5, 0.2 + 0.1j], [0.0, 0.8]])
        covariance = expected_factor @ expected_factor.conj().T

        factor = elephant.causality.granger._upper_cholesky(covariance)

        np.testing.assert_allclose(factor, np.triu(factor), atol=1e-14)
        np.testing.assert_allclose(factor @ factor.conj().T, covariance,
                                   atol=1e-14)
        np.testing.assert_allclose(factor, expected_factor, atol=1e-14)

    def test_pairwise_spectral_granger_float32_analog_signals(self):
        """Exercise the public API with compatible float32 AnalogSignals."""
        rng = np.random.default_rng(728)
        data = rng.normal(size=(101, 2)).astype(np.float32)
        signal_i = AnalogSignal(data[:, 0:1], units=pq.mV,
                                sampling_rate=1000 * pq.Hz)
        signal_j = AnalogSignal(data[:, 1:2], units=pq.mV,
                                sampling_rate=1000 * pq.Hz)
        self.assertEqual(np.asarray(signal_i).dtype, np.float32)
        self.assertEqual(np.asarray(signal_j).dtype, np.float32)

        frequencies, causality = \
            elephant.causality.granger.pairwise_spectral_granger(
                signal_i, signal_j, len_segment=101, num_tapers=3)

        self.assertEqual(len(frequencies), 51)
        for component in causality:
            self.assertEqual(component.shape, (51,))
            self.assertTrue(np.all(np.isfinite(component)))

    def test_spectral_factorization_non_positive_definite_initialization(self):
        spectrum = np.broadcast_to(np.diag([1.0, -0.1]), (9, 2, 2)).copy()
        with self.assertRaisesRegex(ValueError, "positive definite"):
            elephant.causality.granger._spectral_factorization(
                spectrum, num_iterations=10)

    def test_bracket_operator_one_signal(self):
        for n in (9, 10):
            lag_spectrum = np.zeros(n, dtype=complex)
            lag_spectrum[0] = 1.7
            lag_spectrum[1] = 0.3 + 0.2j
            lag_spectrum[-1] = lag_spectrum[1].conjugate()
            if n % 2 == 0:
                lag_spectrum[n // 2] = -0.4

            omega = 2 * np.pi * np.arange(n) / n
            spectrum = np.array([
                sum(lag_spectrum[lag] * np.exp(-1j * freq * lag)
                    for lag in range(n))
                for freq in omega
            ])
            expected = np.array([
                lag_spectrum[0] / 2
                + sum(lag_spectrum[lag] * np.exp(-1j * freq * lag)
                      for lag in range(1, (n - 1) // 2 + 1))
                + (lag_spectrum[n // 2] / 2
                   * np.exp(-1j * freq * n / 2) if n % 2 == 0 else 0)
                for freq in omega
            ])

            result = elephant.causality.granger._bracket_operator(
                spectrum, num_freqs=n, num_signals=1)

            np.testing.assert_allclose(result, expected, atol=1e-12)
            np.testing.assert_allclose(result + result.conj(), spectrum,
                                       atol=1e-12)

    def test_bracket_operator_mult_signal(self):
        n = 9
        num_signals = 3
        rng = np.random.default_rng(10)

        # Construct a Hermitian spectrum from its lag coefficients. The
        # bracket's constant coefficient must be upper triangular and satisfy
        # M_0 + M_0^H = beta_0.
        lag_spectrum = np.zeros((n, num_signals, num_signals), dtype=complex)
        lag_zero = (rng.normal(size=(num_signals, num_signals))
                    + 1j * rng.normal(size=(num_signals, num_signals)))
        lag_spectrum[0] = (lag_zero + lag_zero.conj().T) / 2
        for lag in (1, 2):
            coefficient = (rng.normal(size=(num_signals, num_signals))
                           + 1j * rng.normal(
                               size=(num_signals, num_signals)))
            lag_spectrum[lag] = coefficient
            lag_spectrum[-lag] = coefficient.conj().T
        spectrum = np.fft.fft(lag_spectrum, axis=0)

        expected_lags = np.fft.ifft(spectrum, axis=0)
        expected_lags[(n + 1) // 2:] = 0
        beta_zero = expected_lags[0]
        expected_lags[0] = (np.triu(beta_zero)
                            - np.diag(np.diag(beta_zero)) / 2)
        spectrum_causal_ground_truth = np.fft.fft(expected_lags, axis=0)

        spectrum_causal_est = elephant.causality.granger._bracket_operator(
            spectrum=spectrum,
            num_freqs=n,
            num_signals=num_signals)

        np.testing.assert_array_almost_equal(spectrum_causal_est,
                                             spectrum_causal_ground_truth)

    def test_bracket_operator_mult_signal_even_nyquist(self):
        n = 10
        num_signals = 3
        rng = np.random.default_rng(11)
        lag_spectrum = np.zeros((n, num_signals, num_signals),
                                dtype=complex)
        raw_zero = rng.normal(size=(num_signals, num_signals))
        lag_spectrum[0] = (raw_zero + raw_zero.T) / 2
        for lag in range(1, n // 2):
            coefficient = (rng.normal(size=(num_signals, num_signals))
                           + 1j * rng.normal(
                               size=(num_signals, num_signals)))
            lag_spectrum[lag] = coefficient
            lag_spectrum[-lag] = coefficient.conj().T
        raw_nyquist = (rng.normal(size=(num_signals, num_signals))
                       + 1j * rng.normal(
                           size=(num_signals, num_signals)))
        lag_spectrum[n // 2] = (raw_nyquist + raw_nyquist.conj().T) / 2

        omega = 2 * np.pi * np.arange(n) / n
        spectrum = np.array([
            sum(lag_spectrum[lag] * np.exp(-1j * freq * lag)
                for lag in range(n))
            for freq in omega
        ])
        expected_lag_zero = np.zeros((num_signals, num_signals),
                                     dtype=complex)
        for row in range(num_signals):
            for col in range(num_signals):
                if row < col:
                    expected_lag_zero[row, col] = lag_spectrum[0, row, col]
                elif row == col:
                    expected_lag_zero[row, col] = lag_spectrum[0, row, col] / 2
        expected = np.array([
            expected_lag_zero
            + sum(lag_spectrum[lag] * np.exp(-1j * freq * lag)
                  for lag in range(1, n // 2))
            + lag_spectrum[n // 2] * np.exp(-1j * freq * n / 2) / 2
            for freq in omega
        ])

        result = elephant.causality.granger._bracket_operator(
            spectrum, num_freqs=n, num_signals=num_signals)
        result_lags = np.fft.ifft(result, axis=0)

        np.testing.assert_allclose(result, expected, atol=1e-12)
        np.testing.assert_allclose(
            result + elephant.causality.granger._dagger(result), spectrum,
            atol=1e-12)
        np.testing.assert_allclose(result_lags[0], expected_lag_zero,
                                   atol=1e-12)
        np.testing.assert_allclose(result_lags[n // 2],
                                   lag_spectrum[n // 2] / 2, atol=1e-12)
        np.testing.assert_allclose(
            expected_lag_zero + expected_lag_zero.conj().T,
            lag_spectrum[0], atol=1e-12)

    def test_spectral_factorization(self):
        np.random.seed(11)
        n = 100
        num_signals = 2
        signals = np.random.normal(0, 1, (num_signals, n))

        _, cross_spec = multitaper_cross_spectrum(signals,
                                                  return_onesided=False)

        cross_spec = np.transpose(cross_spec, (2, 0, 1))

        cov_matrix, transfer_function = \
            elephant.causality.granger._spectral_factorization(
                cross_spec, num_iterations=100)

        cross_spec_est = np.matmul(np.matmul(transfer_function, cov_matrix),
                                   elephant.causality.granger._dagger(
                                       transfer_function))

        np.testing.assert_array_almost_equal(cross_spec, cross_spec_est)

    def test_spectral_factorization_non_conv_exception(self):
        np.random.seed(11)
        n = 10
        num_signals = 2
        signals = np.random.normal(0, 1, (num_signals, n))

        _, cross_spec = multitaper_cross_spectrum(signals,
                                                  return_onesided=False)

        cross_spec = np.transpose(cross_spec, (2, 0, 1))

        self.assertRaises(Exception,
                          elephant.causality.granger._spectral_factorization,
                          cross_spec, num_iterations=1)

    def test_spectral_factorization_initial_cond(self):
        wrong_cross_spec = np.array([[[1, 2], [-1, 1]],
                                     [[1, 1], [1, 1]]])
        self.assertRaises(ValueError,
                          elephant.causality.granger._spectral_factorization,
                          wrong_cross_spec, num_iterations=10)

    def test_spectral_factorization_known_var(self):
        """Recover a stable VAR factor with noncommuting coefficients."""
        coefficient_1 = np.array([[0.35, 0.18], [-0.11, 0.25]])
        coefficient_2 = np.array([[0.08, -0.04], [0.06, 0.02]])
        innovation_covariance = np.array([[1.0, 0.35], [0.35, 0.8]])
        self.assertFalse(np.allclose(coefficient_1 @ coefficient_2,
                                     coefficient_2 @ coefficient_1))

        n_freqs = 128
        omega = 2 * np.pi * np.fft.fftfreq(n_freqs)
        identity = np.eye(2)
        ar_polynomial = (identity
                         - coefficient_1 * np.exp(-1j * omega[:, None, None])
                         - coefficient_2 * np.exp(-2j * omega[:, None, None]))
        expected_transfer = np.linalg.solve(
            ar_polynomial, np.broadcast_to(identity, ar_polynomial.shape))
        cross_spectrum = (expected_transfer @ innovation_covariance
                          @ elephant.causality.granger._dagger(
                              expected_transfer))

        covariance, transfer = \
            elephant.causality.granger._spectral_factorization(
                cross_spectrum, num_iterations=300)

        np.testing.assert_allclose(covariance, innovation_covariance,
                                   rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(transfer, expected_transfer,
                                   rtol=1e-7, atol=1e-9)
        reconstructed_spectrum = (transfer @ covariance
                                  @ elephant.causality.granger._dagger(
                                      transfer))
        np.testing.assert_allclose(reconstructed_spectrum, cross_spectrum,
                                   rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(
            np.fft.ifft(transfer, axis=0)[0], np.eye(2),
            rtol=1e-8, atol=1e-10)


    def test_pairwise_spectral_granger_covariance_fs_scaling(self):
        """Recover physical innovation covariance for fs != 1 Hz."""
        coefficient_1 = np.array([[0.35, 0.18], [-0.11, 0.25]])
        coefficient_2 = np.array([[0.08, -0.04], [0.06, 0.02]])
        innovation_covariance = np.array([[1.0, 0.35], [0.35, 0.8]])

        n_freqs = 128
        fs = 1000.0
        normalized_frequencies = np.fft.fftfreq(n_freqs)
        omega = 2 * np.pi * normalized_frequencies
        identity = np.eye(2)
        ar_polynomial = (identity
                         - coefficient_1 * np.exp(-1j * omega[:, None, None])
                         - coefficient_2 * np.exp(-2j * omega[:, None, None]))
        transfer = np.linalg.solve(
            ar_polynomial, np.broadcast_to(identity, ar_polynomial.shape))
        discrete_spectrum = (
            transfer @ innovation_covariance
            @ elephant.causality.granger._dagger(transfer))

        # multitaper_cross_spectrum returns a density per Hz. Its frequency
        # bins are spaced by fs / n_freqs, so the factorization must receive
        # fs times this density to recover the physical covariance.
        frequencies = np.fft.fftfreq(n_freqs, d=1 / fs)
        estimator_spectrum = (
            discrete_spectrum / fs).transpose(2, 1, 0)
        signal_i = AnalogSignal(
            np.zeros((n_freqs, 1)), units=pq.mV,
            sampling_rate=fs * pq.Hz)
        signal_j = AnalogSignal(
            np.zeros((n_freqs, 1)), units=pq.mV,
            sampling_rate=fs * pq.Hz)

        factorization = elephant.causality.granger._spectral_factorization
        factorization_result = {}

        def capture_factorization(*args, **kwargs):
            result = factorization(*args, **kwargs)
            factorization_result["result"] = result
            return result

        with patch.object(
                elephant.causality.granger,
                "segmented_multitaper_cross_spectrum",
                return_value=(frequencies, estimator_spectrum)), \
                patch.object(
                    elephant.causality.granger,
                    "_spectral_factorization",
                    side_effect=capture_factorization) as factorization_mock:
            elephant.causality.granger.pairwise_spectral_granger(
                signal_i, signal_j, len_segment=n_freqs, num_tapers=3,
                term_crit=1e-9)

        assert factorization_mock.call_args.kwargs["term_crit"] == 1e-9
        factorized_spectrum = factorization_mock.call_args.args[0]
        np.testing.assert_allclose(
            factorized_spectrum, discrete_spectrum, rtol=1e-13, atol=1e-13)
        recovered_covariance = factorization_result["result"][0]
        np.testing.assert_allclose(
            recovered_covariance, innovation_covariance,
            rtol=1e-8, atol=1e-10)

    def test_pairwise_spectral_granger_exact_var_spectrum(self):
        """Check directional causality against an exact VAR spectrum.

        Supplying the analytical spectrum isolates the factorization and
        Granger-causality calculations from finite-sample multitaper error.
        """
        coefficient_1 = np.array([[0.35, 0.18], [-0.11, 0.25]])
        coefficient_2 = np.array([[0.08, -0.04], [0.06, 0.02]])
        innovation_covariance = np.array([[1.0, 0.35], [0.35, 0.8]])

        n_freqs = 128
        frequencies = np.fft.fftfreq(n_freqs)
        omega = 2 * np.pi * frequencies
        identity = np.eye(2)
        ar_polynomial = (identity
                         - coefficient_1 * np.exp(-1j * omega[:, None, None])
                         - coefficient_2 * np.exp(-2j * omega[:, None, None]))
        transfer = np.linalg.solve(
            ar_polynomial, np.broadcast_to(identity, ar_polynomial.shape))
        cross_spectrum = (transfer @ innovation_covariance
                          @ elephant.causality.granger._dagger(transfer))

        # The spectral estimator returns (signal, signal, frequency), while
        # pairwise_spectral_granger transposes its output before factorizing.
        estimator_spectrum = cross_spectrum.transpose(2, 1, 0)
        with patch.object(
                elephant.causality.granger,
                "segmented_multitaper_cross_spectrum",
                return_value=(frequencies, estimator_spectrum)):
            estimated_frequencies, result = (
                elephant.causality.granger.pairwise_spectral_granger(
                    np.zeros(n_freqs), np.zeros(n_freqs), fs=1))

        positive = frequencies >= 0
        expected_spectrum = cross_spectrum[positive]
        expected_transfer = transfer[positive]
        covariance = innovation_covariance

        h_tilde_xx = (expected_transfer[:, 0, 0]
                      + covariance[0, 1] / covariance[0, 0]
                      * expected_transfer[:, 0, 1])
        h_tilde_yy = (expected_transfer[:, 1, 1]
                      + covariance[0, 1] / covariance[1, 1]
                      * expected_transfer[:, 1, 0])

        expected_y_x = np.log(
            expected_spectrum[:, 0, 0].real
            / (h_tilde_xx * covariance[0, 0]
               * h_tilde_xx.conj()).real)
        expected_x_y = np.log(
            expected_spectrum[:, 1, 1].real
            / (h_tilde_yy * covariance[1, 1]
               * h_tilde_yy.conj()).real)
        expected_instantaneous = np.log(
            (h_tilde_xx * covariance[0, 0] * h_tilde_xx.conj()).real
            * (h_tilde_yy * covariance[1, 1] * h_tilde_yy.conj()).real)
        expected_instantaneous -= np.linalg.slogdet(expected_spectrum)[1]
        expected_total = (expected_x_y + expected_y_x
                          + expected_instantaneous)

        np.testing.assert_allclose(estimated_frequencies,
                                   frequencies[positive], atol=0, rtol=0)
        np.testing.assert_allclose(result.directional_causality_x_y,
                                   expected_x_y, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(result.directional_causality_y_x,
                                   expected_y_x, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(result.instantaneous_causality,
                                   expected_instantaneous,
                                   rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(result.total_interdependence,
                                   expected_total, rtol=1e-9, atol=1e-11)

    def test_spectral_factorization_scale_invariance(self):
        """Convergence and transfer are invariant to signal amplitude."""
        coefficient_1 = np.array([[0.35, 0.18], [-0.11, 0.25]])
        coefficient_2 = np.array([[0.08, -0.04], [0.06, 0.02]])
        innovation_covariance = np.array([[1.0, 0.35], [0.35, 0.8]])

        n_freqs = 128
        omega = 2 * np.pi * np.fft.fftfreq(n_freqs)
        identity = np.eye(2)
        ar_polynomial = (identity
                         - coefficient_1 * np.exp(-1j * omega[:, None, None])
                         - coefficient_2 * np.exp(-2j * omega[:, None, None]))
        transfer = np.linalg.solve(
            ar_polynomial, np.broadcast_to(identity, ar_polynomial.shape))
        spectrum = (transfer @ innovation_covariance
                    @ elephant.causality.granger._dagger(transfer))

        reference_covariance, reference_transfer = (
            elephant.causality.granger._spectral_factorization(
                spectrum, num_iterations=300, term_crit=1e-12))

        for amplitude in (1e-6, 1e-3, 1.0, 1e3, 1e6):
            scaled_covariance, scaled_transfer = (
                elephant.causality.granger._spectral_factorization(
                    spectrum * amplitude**2,
                    num_iterations=300, term_crit=1e-12))
            np.testing.assert_allclose(
                scaled_covariance / amplitude**2,
                reference_covariance, rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(
                scaled_transfer, reference_transfer,
                rtol=1e-8, atol=1e-10)

    def test_spectral_factorization_complex_constant_spectrum(self):
        """Preserve a complex constant spectrum and its factor."""
        factor = np.array([[1.2, 0.3 + 0.2j], [0.0, 0.9]])
        spectrum_0 = factor @ factor.conj().T
        spectrum = np.broadcast_to(spectrum_0, (9, 2, 2)).copy()

        factorization = elephant.causality.granger._spectral_factorization(
            spectrum, num_iterations=10)
        covariance, transfer = factorization

        np.testing.assert_allclose(covariance, spectrum_0, atol=1e-12)
        expected_transfer = np.broadcast_to(np.eye(2), (9, 2, 2))
        np.testing.assert_allclose(transfer, expected_transfer, atol=1e-12)

    def test_spectral_factorization_scalar_ar1(self):
        n_freqs = 256
        omega = 2 * np.pi * np.fft.fftfreq(n_freqs)
        expected_transfer = 1 / (1 - 0.75 * np.exp(-1j * omega))
        spectrum = (2 * np.abs(expected_transfer) ** 2)[:, None, None]

        covariance, transfer = \
            elephant.causality.granger._spectral_factorization(
                spectrum, num_iterations=100)

        np.testing.assert_allclose(covariance, [[2.0]], atol=1e-11)
        np.testing.assert_allclose(
            transfer, expected_transfer[:, None, None], atol=1e-10)
        np.testing.assert_allclose(
            np.fft.ifft(transfer, axis=0)[0], [[1.0]], atol=1e-12)

    def test_spectral_factorization_independent_channels(self):
        n_freqs = 64
        omega = 2 * np.pi * np.fft.fftfreq(n_freqs)
        transfer = np.zeros((n_freqs, 2, 2), dtype=complex)
        transfer[:, 0, 0] = 1 / (1 - 0.4 * np.exp(-1j * omega))
        transfer[:, 1, 1] = 1 / (1 - 0.7 * np.exp(-1j * omega))
        covariance_true = np.diag([1.3, 0.8])
        spectrum = (transfer @ covariance_true
                    @ elephant.causality.granger._dagger(transfer))

        covariance, estimated_transfer = \
            elephant.causality.granger._spectral_factorization(
                spectrum, num_iterations=100)

        np.testing.assert_allclose(covariance, covariance_true, atol=1e-10)
        np.testing.assert_allclose(covariance - np.diag(np.diag(covariance)),
                                   0, atol=1e-12)
        np.testing.assert_allclose(estimated_transfer[:, 0, 1], 0,
                                   atol=1e-12)
        np.testing.assert_allclose(estimated_transfer[:, 1, 0], 0,
                                   atol=1e-12)
        reconstructed_spectrum = (
            estimated_transfer @ covariance
            @ elephant.causality.granger._dagger(estimated_transfer))
        np.testing.assert_allclose(reconstructed_spectrum, spectrum,
                                   rtol=2e-5, atol=1e-8)

    def test_dagger_2d(self):
        matrix_array = np.array([[1j, 0], [2, 3]], dtype=complex)

        true_dagger = np.array([[-1j, 2], [0, 3]], dtype=complex)

        dagger_matrix_array = elephant.causality.granger._dagger(matrix_array)

        np.testing.assert_array_equal(true_dagger, dagger_matrix_array)

    def test_total_channel_interdependence_equals_transformed_coherence(self):
        np.random.seed(11)
        n = int(2**8)
        num_signals = 2
        signals = np.random.normal(0, 1, (num_signals, n))

        freqs, coh, phase_lag = multitaper_coherence(signals[0], signals[1],
                                                     len_segment=2**7,
                                                     num_tapers=2)
        f, spectral_causality = \
            elephant.causality.granger.pairwise_spectral_granger(
                signals[0], signals[1], len_segment=2**7, num_tapers=2)

        total_interdependence = spectral_causality[3]
        # Cut last frequency due to length of segment being even and
        # multitaper_coherence using the real FFT in contrast to
        # pairwise_spectral_granger which has to use the full FFT.
        true_total_interdependence = -np.log(1 - coh)[:-1]
        np.testing.assert_allclose(total_interdependence,
                                   true_total_interdependence, atol=1e-5)

    def test_pairwise_spectral_granger_against_ground_truth(self):
        """
        Test pairwise_spectral_granger using an example from Ding et al. 2006

        Please follow the link below for more details:
        https://gin.g-node.org/NeuralEnsemble/elephant-data/src/master/unittest/causality/granger/pairwise_spectral_granger  # noqa

        """
        from elephant.datasets import download_datasets

        repo_path = \
            r"unittest/causality/granger/pairwise_spectral_granger/data"

        files_to_download = [
            ("time_series.npy", "54e0b3fbd904ccb48c75228c070a1a2a"),
            ("weights.npy", "eb1fc5590da5507293c63b25b1e3a7fc"),
            ("noise_covariance.npy", "6f80ccff2b2aa9485dc9c01d81570bf5")
        ]

        downloaded_files = {}
        for filename, checksum in files_to_download:
            downloaded_files[filename] = {
                'filename': filename,
                'path': download_datasets(repo_path=f"{repo_path}/{filename}",
                                          checksum=checksum)}

        signals = np.load(downloaded_files['time_series.npy']['path'])
        weights = np.load(downloaded_files['weights.npy']['path'])
        cov = np.load(downloaded_files['noise_covariance.npy']['path'])

        # Estimate spectral Granger Causality
        f, spectral_causality = \
            elephant.causality.granger.pairwise_spectral_granger(
                signals[0], signals[1], len_segment=2**7, num_tapers=3)

        # Calculate ground truth spectral Granger Causality
        # Formulae taken from Ding et al., Granger Causality: Basic Theory and
        # Application to Neuroscience, 2006
        fn = np.linspace(0, np.pi, len(f))
        freqs_for_theo = np.array([1, 2])[:, np.newaxis] * fn
        A_theo = (np.identity(2)[np.newaxis]
                  - weights[0] * np.exp(
                      - 1j * freqs_for_theo[0][:, np.newaxis, np.newaxis]))
        A_theo -= weights[1] * np.exp(
            - 1j * freqs_for_theo[1][:, np.newaxis, np.newaxis])

        H_theo = np.array([[A_theo[:, 1, 1], -A_theo[:, 0, 1]],
                          [-A_theo[:, 1, 0], A_theo[:, 0, 0]]])
        H_theo /= np.linalg.det(A_theo)
        H_theo = np.moveaxis(H_theo, 2, 0)

        S_theo = np.matmul(np.matmul(H_theo, cov),
                           elephant.causality.granger._dagger(H_theo))

        H_tilde_xx = (H_theo[:, 0, 0] + (cov[0, 1] /
                                         cov[0, 0] * H_theo[:, 0, 1]))
        H_tilde_yy = (H_theo[:, 1, 1] + (cov[0, 1] /
                                         cov[1, 1] * H_theo[:, 1, 0]))

        true_directional_causality_y_x = np.log(S_theo[:, 0, 0].real /
                                                (H_tilde_xx
                                                 * cov[0, 0]
                                                 * H_tilde_xx.conj()).real)

        true_directional_causality_x_y = np.log(S_theo[:, 1, 1].real /
                                                (H_tilde_yy * cov[1, 1] *
                                                 H_tilde_yy.conj()).real)

        true_instantaneous_causality = np.log(
            (H_tilde_xx * cov[0, 0] * H_tilde_xx.conj()).real
            * (H_tilde_yy * cov[1, 1] * H_tilde_yy.conj()).real)
        true_instantaneous_causality -= np.linalg.slogdet(S_theo)[1]

        np.testing.assert_allclose(
            spectral_causality.directional_causality_x_y,
            true_directional_causality_x_y, atol=0.06)

        np.testing.assert_allclose(
            spectral_causality.directional_causality_y_x,
            true_directional_causality_y_x, atol=0.06)

        np.testing.assert_allclose(
            spectral_causality.instantaneous_causality,
            true_instantaneous_causality, atol=0.06)

    def test_pairwise_spectral_granger_against_r_grangers(self):
        """
        Test pairwise_spectral_granger against R grangers implementation

        Please follow the link below for more details:
        https://gin.g-node.org/NeuralEnsemble/elephant-data/src/master/unittest/causality/granger/pairwise_spectral_granger  # noqa

        """
        from elephant.datasets import download_datasets

        repo_path = \
            r"unittest/causality/granger/pairwise_spectral_granger/data"

        files_to_download = [
            ("time_series_small.npy", "b33dc12d4291db7c2087dd8429f15ab4"),
            ("gc_matrix.npy", "c57262145e74a178588ff0a1004879e2")
        ]

        downloaded_files = {}
        for filename, checksum in files_to_download:
            downloaded_files[filename] = {
                'filename': filename,
                'path': download_datasets(repo_path=f"{repo_path}/{filename}",
                                          checksum=checksum)}

        signal = np.load(downloaded_files['time_series_small.npy']['path'])
        gc_matrix = np.load(downloaded_files['gc_matrix.npy']['path'])

        denom = 20
        f, spectral_causality = \
            elephant.causality.granger.pairwise_spectral_granger(
                signal[0], signal[1], len_segment=int(len(signal[0]) / denom),
                num_tapers=15, fs=1, num_iterations=50)

        np.testing.assert_allclose(gc_matrix[::denom, 0], f, atol=4e-5)
        np.testing.assert_allclose(gc_matrix[::denom, 1],
                                   spectral_causality[0], atol=0.085)
        np.testing.assert_allclose(gc_matrix[::denom, 2],
                                   spectral_causality[1], atol=0.035)


if __name__ == '__main__':
    unittest.main()
