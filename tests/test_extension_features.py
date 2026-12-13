"""Critical invariants for adaptive features, PCA and learning subsets."""
import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.evaluation import stratified_training_prefix
from src.feature_experiments import CoursePCA,ReducedAttributePreprocessor
from src.extension_experiments import paired_prediction_interval
from src.data import INPUT_COLS,load_quantified,raw_quantified_path
from src.preprocessing import yearly_user_flag


class ExtensionFeatureTests(unittest.TestCase):
    def test_pca_training_scaling_ignores_test_extremes_and_drops_constants(self):
        train=np.array([[0.,2.,9.],[1.,1.,9.],[2.,4.,9.],[3.,5.,9.]])
        pca=CoursePCA("condition_covariance").fit(train)
        means=pca.mean_.copy()
        pca.transform([[1000.,-1000.,9.]])
        np.testing.assert_array_equal(pca.mean_,means)
        np.testing.assert_allclose(pca.mean_,[1.5,3.])
        self.assertEqual(pca.n_active_,2)

    def test_broken_stick_zero_components_gives_an_intercept_only_fit(self):
        train=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        pca=CoursePCA("broken_stick").fit(train)
        self.assertEqual(pca.n_components_,0)
        transformed=pca.transform(train)
        np.testing.assert_array_equal(transformed,np.zeros((4,1)))
        fitted=LogisticRegression().fit(transformed,[0,0,1,1])
        self.assertEqual(len(fitted.predict(transformed)),4)

    def test_learning_prefixes_are_nested_and_exclude_outer_test_rows(self):
        y=np.tile([0,1],100)
        train=np.arange(160)
        subsets=[stratified_training_prefix(train,y,f,1) for f in [.1,.25,.5,.75,1.]]
        for first,second in zip(subsets,subsets[1:]):
            self.assertTrue(set(first)<=set(second))
            self.assertFalse(set(first)&set(range(160,200)))
            self.assertEqual(np.bincount(y[first]).tolist(),[len(first)//2]*2)

    def test_paired_interval_is_zero_for_identical_predictions(self):
        effect,lower,upper=paired_prediction_interval([0,0,1,1],[0,1,0,1],[0,1,0,1],99)
        self.assertEqual((effect,lower,upper),(0.,0.,0.))

    def test_reduced_selection_and_scales_do_not_change_on_test_extremes(self):
        if not raw_quantified_path().exists():self.skipTest('Raw data unavailable')
        frame=load_quantified().iloc[:240]
        training=frame[INPUT_COLS].iloc[:200]
        selector=ReducedAttributePreprocessor().fit(training,yearly_user_flag(frame.Cannabis.iloc[:200]))
        selected=selector.selected_attributes_.copy();scores=selector.scores_.copy()
        testing=frame[INPUT_COLS].iloc[200:].copy();testing['Nscore']=1e6
        selector.transform(testing)
        self.assertEqual(len(selected),4)
        self.assertEqual(selector.selected_attributes_,selected)
        np.testing.assert_array_equal(selector.scores_,scores)
        pre=selector.preprocessor_
        if 'scores' in pre.named_transformers_:
            scaler=pre.named_transformers_['scores']
            np.testing.assert_allclose(scaler.mean_,training[list(scaler.feature_names_in_)].mean())
