from copy import deepcopy
import numpy as np
import pytest
from audit_results import tables, verify
from verify_cache import ap, dice, paired_changes, redact
from transfer import evaluate


def test_aggregate_evidence():
    verify(*tables())


@pytest.mark.parametrize('which', ['cost','epoch','mean','switch','transfer'])
def test_table_mutation(which):
    report, history, changes, transfer = deepcopy(tables())
    if which == 'cost':
        report['folds'][0]['cost'] += 1
    elif which == 'epoch':
        history['runs']['ksdd-0-contrast-17']['best_epoch'] += 1
    elif which == 'mean':
        report['results']['ksdd']['methods']['gray']['mean']['ap'] += .02
    elif which == 'switch':
        changes['ksdd2']['17']['rescued'] += 1
    else:
        transfer['test']['adjusted']['tp'] += 1
    with pytest.raises(ValueError):
        verify(report, history, changes, transfer)


def test_ranking_and_dice():
    assert ap([0,1,1],[2,2,1]) == pytest.approx(.25+1/3)
    z = np.zeros((2,3), bool)
    assert dice(z,z)==1 and dice(z,~z)==0
    assert dice(~z,np.array([[1,0,1],[1,0,0]],bool)) == pytest.approx(2/3)


def test_pairing_and_transfer():
    y = np.array([True,True,False,False])
    a = np.array([True,False,False,True])
    assert paired_changes(y,a,~a)==dict(new_miss=1,rescued=1,avoided_fp=1,new_fp=1)
    stats = evaluate(y, [1,.5,.5,0], 1, .5)
    assert stats['changed']==2 and stats['adjusted']['cost']==1
    with pytest.raises(ValueError):
        evaluate(y, [1,np.nan,.5,0], 1, .5)


def test_filenames_excluded():
    a = dict(duplicate_pairs=[dict(kept='private', excluded='private', identical_source_bytes=True,
             foreground_union=0, mask_iou=None, kept_fold=1, excluded_fold=2)])
    redact(a)
    assert 'private' not in str(a) and a['duplicates']['cross_fold']==1
