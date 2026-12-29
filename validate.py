"""Check the aggregate relationships and signs without accessing survey data."""
import pathlib,json,math
root=pathlib.Path(__file__).resolve().parent
def get(name):return json.loads((root/(name+'.json')).read_text(encoding='utf-8-sig'))
def require(c,msg):
    if not c:raise ValueError(msg)
def main():
    derived,restricted=get('aggregate')['runs']
    direct,=get('official-result')['runs']
    check=get('check')
    links=get('linkage')
    require((derived['training'],restricted['training'],direct['training'])==('composite','restricted','official'),'names')
    for tag,n,event,miss in [('NHANES3',13793,1091,273),('NHANES4',16531,1150,348)]:
        a=links[tag]['all']
        require((a['n'],a['linked_events'],a['derived_events'],a['restricted_missing'])==(n,event,event,miss),'events')
        require(all(a[k]==0 for k in ['full_status_mismatch','before96_censored','derived_extra','derived_missing','restricted_extra']),'label mismatch')
    tr=links['NHANES3']
    require(tr['all']['time_exm_mismatch']==10309 and links['NHANES4']['all']['time_exm_mismatch']==0,'time')
    require(tr['timing']['first_source']==tr['timing']['last_source']==240 and tr['timing']['first_cdc']==241 and tr['timing']['last_cdc']==373 and tr['timing']['crossing_months']['240']==1667,'capping')
    for a in [derived,restricted,direct]:
        require(a['max_score_residual']<1e-8 and (a['n_train'],a['n_test'])==(13793,16531),'fits')
        require((a['train_events'],a['test_events'])==((818,802) if a is restricted else (1091,1150)),'outcomes')
        for name,r in a['by_weight'].items():
            tag='restricted' if a is restricted else 'composite'
            q=check[tag][name]
            require(r['fixed_wins']==512 and r['personal_gain']<0<r['shared_lower'],'gain')
            require(r['kind']=='bounded' and -1e-10<=r['upper']-r['lower']<1e-8,'bounds')
            require(q['column']==493 and q['support_separation']>3e-6 and q['upper_gain']<0 and q['upper']-q['lower']<1e-7,'witness')
            require(abs(q['lower']-r['lower'])<1e-9 and abs(q['break_even']-r['attained_cost'])<1e-9,'consistency')
            require((q['full'],q['partial'])==(r['full'],r['part']),'mass counts')
    h=derived['historical']
    require(h['uniform_derivative']<0 and h['r0.512878']<0<h['r0.512877'],'uniform')
    require(h['k1043']['upper']<0<h['k1042']['lower'],'sparse')
    for name,a,b in [('equal',.063072,.045027),('exam',.112103,.106907)]:
        require(abs(derived['by_weight'][name]['lower']-a)<5e-7 and abs(restricted['by_weight'][name]['lower']-b)<5e-7,'reported value')
        for k in ['lower','upper','shared_gain','personal_gain']:
            require(abs(direct['by_weight'][name][k]-derived['by_weight'][name][k])<1e-10,'refit')
    print('Verified cohort counts, endpoint reconciliation, time truncation, both historical thresholds, four column certificates and the direct NCHS refit.')
if __name__=='__main__':main()
