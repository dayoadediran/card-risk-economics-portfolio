import sys, glob, os, duckdb
pq = sys.argv[1]
c = duckdb.connect(); c.execute(f"create view loans as select * from read_parquet('{pq}')")
os.makedirs('outputs', exist_ok=True)
for f in sorted(glob.glob('sql/*.sql')):
    df = c.execute(open(f).read()).df()
    name = os.path.basename(f).replace('.sql','')
    df.to_csv(f'outputs/{name}.csv', index=False)
    print('\n==', name); print(df.to_string(index=False))
