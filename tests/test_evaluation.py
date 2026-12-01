import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import ranking_metrics, temporal_split

def test_known_ranking():
    result=ranking_metrics([1,9,2],{1,2},3)
    assert result['precision']==pytest.approx(2/3)
    assert result['recall']==1
    assert result['ndcg']==pytest.approx(1.5/(1+1/np.log2(3)))
    assert result['hit_rate']==1

def test_no_hits():
    assert ranking_metrics([9,8],{1,2},2)==dict(precision=0,recall=0,ndcg=0,hit_rate=0)

def test_perfect_ranking():
    assert ranking_metrics([1,2],{1,2},2)['ndcg']==1

def test_empty_relevance_rejected():
    with pytest.raises(ValueError):ranking_metrics([1],set())

def test_short_list_precision_fixed_k():
    assert ranking_metrics([1],{1},10)['precision']==.1

def test_temporal_ties_do_not_cross_boundary():
    ratings=pd.DataFrame({'timestamp':[1,2,3,4,4], 'userId':[1]*5,'movieId':range(5),'rating':[4]*5})
    train,test,cutoff=temporal_split(ratings)
    assert train.timestamp.max()<test.timestamp.min()
    assert len(test)==2
    assert cutoff==4
