import csv
import unittest
from pathlib import Path
from parse_data import ROOT,DATA,text_norm,address_norm,zip_norm,first_number,numeric,read_csv
from benchmark import features,calc
from build_labels import any_geo
def sample(addr,name='Example Park',zip='07066',city='Clark',state='NJ'):
    return {'name':name,'address':addr,'name_norm':text_norm(name),'address_norm':address_norm(addr),
            'zip_norm':zip_norm(zip),'city_norm':text_norm(city),'state_norm':text_norm(state),
            'house_number':first_number(address_norm(addr))}
class TestNormalization(unittest.TestCase):
    def test_zip(self):
        self.assertEqual(zip_norm('7066'),'07066')
        self.assertEqual(zip_norm('07066-1234'),'07066')
        self.assertEqual(zip_norm(''),'')
    def test_street(self):
        self.assertEqual(address_norm('767 Fifth Avenue'),'767 5TH AVE')
        self.assertEqual(address_norm('Various'),'')
        self.assertEqual(first_number(address_norm('1-5 Main Street')),'')
    def test_numeric(self):
        self.assertEqual(numeric('100.00'),numeric('100'))
        self.assertEqual(numeric('0'),'')
    def test_exact(self):
        self.assertEqual(features(sample('767 Fifth Avenue'),sample('767 5th Ave.'))['method_a'],1)
    def test_neighbor(self):
        f=features(sample('767 Fifth Avenue'),sample('769 Fifth Avenue'))
        self.assertEqual(f['hard_conflict'],1)
        self.assertEqual(f['method_a'],0)
    def test_missing(self):
        self.assertFalse(any_geo(sample('',zip='',city='',state=''),sample('',zip='',city='',state='')))
        self.assertEqual(features(sample('Various'),sample('Various'))['method_a'],0)
    def test_metrics(self):
        m=calc([1,1,0,0],[1,0,1,0])
        self.assertEqual((m['tp'],m['fp'],m['fn'],m['tn']),(1,1,1,1))
        self.assertEqual((m['precision'],m['recall']),(.5,.5))
    def test_holdout(self):
        if not (DATA/'silver_labels.csv').exists():self.skipTest('No constructed benchmark yet')
        labels=read_csv(DATA/'silver_labels.csv')
        by={r['record_id']:r for r in read_csv(DATA/'properties.csv')}
        dev={p[k] for p in labels if p['partition']=='development' for k in ('left_id','right_id')}
        test={p[k] for p in labels if p['partition']=='test' for k in ('left_id','right_id')}
        self.assertFalse(dev & test)
        self.assertEqual(len(labels),len({p['pair_id'] for p in labels}))
        self.assertTrue(all(by[p['left_id']]['cik']!=by[p['right_id']]['cik'] for p in labels))
    def test_actual_outputs(self):
        m=ROOT/'results/metrics.csv'
        if not m.exists():self.skipTest('Benchmark results not generated yet')
        predictions=read_csv(ROOT/'results/test_predictions.csv')
        metrics=read_csv(m)
        for k,row in zip(('method_a','method_b','method_c'),metrics):
            computed=calc([int(p['label']) for p in predictions],[int(p[k]) for p in predictions])
            for field in ('tp','fp','fn','tn','precision','recall','f1'):
                self.assertAlmostEqual(computed[field],float(row[field]))
if __name__=='__main__':unittest.main()
