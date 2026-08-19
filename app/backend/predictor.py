"""
HDBPricePredictor — inference wrapper for the trained HDB resale price model.
Mirrors the class defined in Section 7 of 01_hdb_resale_price_prediction.ipynb.
"""
import joblib
import pandas as pd
from scipy.stats import norm


class HDBPricePredictor:
    def __init__(self, bundle_path: str):
        self.bundle = joblib.load(bundle_path)
        self.model = self.bundle['model']
        self.cat_cols = self.bundle['feature_cols_categorical']
        self.num_cols = self.bundle['feature_cols_numeric']
        self.valid_categories = self.bundle['valid_categories']
        self.numeric_ranges = self.bundle['numeric_ranges']
        self.residual_std = self.bundle['residual_std']

    def metadata(self):
        return {
            'model_version': self.bundle['version'],
            'model_type': self.bundle['model_type'],
            'trained_on_rows': self.bundle['trained_on_rows'],
            'train_date_cutoff': self.bundle['train_date_cutoff'],
            'test_metrics': {
                k: (float(v) if hasattr(v, 'item') or isinstance(v, (int, float)) else v)
                for k, v in self.bundle['test_metrics'].items()
            },
            'valid_categories': self.valid_categories,
            'numeric_ranges': self.numeric_ranges,
        }

    def _validate(self, record: dict):
        errors = []
        for c in self.cat_cols:
            if c not in record or record[c] in (None, ''):
                errors.append(f'Missing required field: {c}')
            elif record[c] not in self.valid_categories[c]:
                errors.append(
                    f'"{record[c]}" is not a recognized value for {c}.'
                )
        for c in self.num_cols:
            if c not in record or record[c] is None:
                errors.append(f'Missing required field: {c}')
            else:
                lo, hi = self.numeric_ranges[c]
                if not (lo * 0.5 <= record[c] <= hi * 1.5):
                    errors.append(
                        f'{c}={record[c]} is far outside the typical training range '
                        f'[{lo:.1f}, {hi:.1f}] — estimate may be unreliable.'
                    )
        return errors

    def predict(self, record: dict, interval: float = 0.90):
        errors = self._validate(record)
        if errors:
            return {'error': errors}

        X = pd.DataFrame([{c: record[c] for c in self.cat_cols + self.num_cols}])
        for c in self.cat_cols:
            X[c] = pd.Categorical(X[c], categories=self.valid_categories[c])

        point_estimate = float(self.model.predict(X)[0])

        z = norm.ppf(0.5 + interval / 2)
        margin = z * self.residual_std

        return {
            'predicted_price_sgd': round(point_estimate),
            'prediction_interval': {
                'lower': round(max(0, point_estimate - margin)),
                'upper': round(point_estimate + margin),
                'confidence': interval,
            },
            'model_version': self.bundle['version'],
        }
