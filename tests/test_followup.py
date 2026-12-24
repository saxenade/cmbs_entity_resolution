import unittest
from ablation_no_embeddings import WEIGHTS,load_split,measure,predict,string_score,tune
from benchmark import RESULTS,read_csv
from check_llm_reasons import claims_same_name_and_address


class TestAblation(unittest.TestCase):
    def pair(self,**changes):
        return {'method_a':0,'blocked_in':1,'hard_conflict':0,'address_similarity':1.0,
                'name_similarity':1.0,'label':'1',**changes}
    def test_guards_still_apply(self):
        self.assertAlmostEqual(string_score(self.pair(name_similarity=0.3),.55,.15),(.55+.045)/.7)
        pairs=[self.pair(),self.pair(hard_conflict=1),self.pair(blocked_in=0),
               self.pair(method_a=1,address_similarity=0.0,name_similarity=0.0)]
        self.assertEqual(predict(pairs,.75,.55,.15),[1,0,0,1])
    def test_saved_ablation_reproduces(self):
        path=RESULTS/'ablation_no_embeddings.csv'
        if not path.exists():self.skipTest('Run ablation_no_embeddings.py first')
        dev,test,_=load_split()
        for (address,name),row in zip(WEIGHTS,read_csv(path)):
            cutoff=tune(dev,address,name)
            self.assertAlmostEqual(cutoff,float(row['cutoff']))
            m=measure(test,cutoff,address,name)
            self.assertEqual([m[k] for k in ('tp','fp','fn','tn')],[int(row[k]) for k in ('tp','fp','fn','tn')])


class TestReasonCheck(unittest.TestCase):
    def test_claim_detection(self):
        self.assertTrue(claims_same_name_and_address('Both records have the same name, address, city'))
        self.assertFalse(claims_same_name_and_address('The addresses are different.'))


if __name__=='__main__':unittest.main()
