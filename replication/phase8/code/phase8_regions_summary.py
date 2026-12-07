"""Compare the archived regional squared-error enclosures using exact rationals."""

import csv
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parent / 'phase8'
REGIONS = ('left_interior', 'interface_strip', 'right_interior')
COORDINATES = ('physical', 'resistance')
TRAINING = ('legacy','improved')


def region_shares(bounds, name):
    """Enclose e_i/sum(e_j) using monotonicity in e_i and all other e_j."""
    lo, hi = bounds[name]
    other = [b for region,b in bounds.items() if region != name]
    others_lo = sum(b[0] for b in other)
    others_hi = sum(b[1] for b in other)
    if hi+others_hi == 0:
        return '', '', 'identically_zero_total'
    status = 'positive_total' if lo+others_lo > 0 else 'conditional_on_positive_total'
    minimum = lo/(lo+others_hi) if lo+others_hi else F(1)
    maximum = hi/(hi+others_lo) if hi+others_lo else F(0)
    return minimum, maximum, status


def dominant_region(bounds):
    candidates = []
    for name, (lo,hi) in bounds.items():
        competing = [b for region,b in bounds.items() if region != name]
        if lo > max(b[1] for b in competing):
            return name,name
        if hi >= max(b[0] for b in competing):
            candidates.append(name)
    return 'undecided', '|'.join(candidates)


def summarize(source):
    bounds, partitions, cases = {}, {}, {}
    for row in source:
        case, training, coordinate, region = (row[k] for k in ('case','training','coordinate','region'))
        if training not in TRAINING or coordinate not in COORDINATES or region not in REGIONS:
            raise ValueError(f'Unrecognized arm or region for {case}')
        cases[case] = None
        a,b = F(row['xlo']),F(row['xhi'])
        lo,hi = F(row['lower_sq']),F(row['upper_sq'])
        if not (0<=a<b<=1 and 0<=lo<=hi):
            raise ValueError(f'Invalid interval for {case} {region}')
        partition = partitions.setdefault(case,{})
        if partition.setdefault(region,(a,b)) != (a,b):
            raise ValueError(f'Mismatched physical cuts for {case} {region}')
        arm = bounds.setdefault((case,training,coordinate),{})
        if region in arm:
            raise ValueError(f'Duplicate regional interval for {case} {training} {coordinate} {region}')
        arm[region] = lo,hi
    output = []
    for case in cases:
        parts = partitions[case]
        if set(parts)!=set(REGIONS):
            raise ValueError(f'Incomplete physical partition for {case}')
        left,strip,right = [parts[r] for r in REGIONS]
        if left[0]!=0 or left[1]!=strip[0] or strip[1]!=right[0] or right[1]!=1:
            raise ValueError(f'Physical partition does not cover the square for {case}')
        for training in TRAINING:
            original, mapped = [bounds.get((case,training,c),{}) for c in COORDINATES]
            if any(set(b)!=set(REGIONS) for b in (original,mapped)):
                raise ValueError(f'Incomplete original/resistance comparison for {case} {training}')
            most = {c:dominant_region(b) for c,b in zip(COORDINATES,(original,mapped))}
            for region in REGIONS:
                old_low,old_high = original[region]
                new_low,new_high = mapped[region]
                dmin,dmax = new_low-old_high,new_high-old_low
                outcome = ('improved' if dmax<0 else 'degraded' if dmin>0 else
                           'equal' if dmin==dmax==0 else 'undecided')
                record = dict(case=case,training=training,region=region,xlo=parts[region][0],
                              xhi=parts[region][1],physical_lower_sq=old_low,physical_upper_sq=old_high,
                              resistance_lower_sq=new_low,resistance_upper_sq=new_high,
                              resistance_minus_physical_lower_sq=dmin,resistance_minus_physical_upper_sq=dmax,
                              comparison=outcome,guaranteed_abs_change_sq=max(F(0),-dmax,dmin))
                for c,table in zip(COORDINATES,(original,mapped)):
                    share0,share1,status = region_shares(table,region)
                    dom,candidates = most[c]
                    record.update({c+'_share_lower':share0,c+'_share_upper':share1,c+'_share_status':status,
                                   c+'_dominant_region':dom,c+'_possible_dominant_regions':candidates})
                output.append(record)
    return output


def main():
    with (ROOT/'evidence'/'regional_audit.csv').open(encoding='utf-8',newline='') as f:
        rows = summarize(csv.DictReader(f))
    if len(rows)!=36:
        raise ValueError(f'Expected 6 cases, two training arms, and three regions; received {len(rows)} rows')
    target = ROOT/'region_comparisons.csv'
    with target.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} regional comparisons from the archived enclosures in {target.name}.')


if __name__=='__main__':
    main()
