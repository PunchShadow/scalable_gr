import pytest

from sgr import trace_check

HEADER = ("run_id,trace_id,design,rr,batch,attach,round,axis,direction,cost_version,tile_x,tile_y,tile_z,"
          "V,A,L,X,D,unfinished_nets,ready_tasks,owner_runs,cross_core_runs,step_us")
BATCH_HEADER = ("run_id,trace_id,design,rr,batch,device,variant,seed,list_us,dispatch_us,sweep_us,wait_us,"
                "trace_commit_us,wall_us,dram_read_B,dram_write_B,peak_alloc_B,peak_local_B,spill_B,"
                "noc_payload_B,attachments,nets,valid,status")
BATCH_ROW = "r,t,d,1,0,RTX4090,gamer,0,NA,NA,1.0,NA,1.0,3.0,NA,NA,8,NA,NA,NA,2,2,1,ok"


def step(V=100, A=40, L=100, X=100, D=7):
    return f"r,t,d,1,0,0,1,H,both,0,NA,NA,NA,{V},{A},{L},{X},{D},3,3,12,NA,5.0"


def write(tmp_path, *lines, name="steps.csv"):
    path = tmp_path / name
    path.write_text("".join(line + "\n" for line in lines))
    return path


def test_trace_check_rejects_bad_rows(tmp_path):
    good = HEADER + "\n" + step()
    assert trace_check.check_steps(write(tmp_path, good)) == []
    bad = good.replace(",100,40,100,100,7,", ",100,40,100,100,41,")  # D > A
    errors = trace_check.check_steps(write(tmp_path, bad))
    assert len(errors) == 1 and "D <= A" in errors[0] and "line 2" in errors[0]
    assert trace_check.check_steps(write(tmp_path, good.replace("run_id,trace_id", "trace_id,run_id")))


@pytest.mark.parametrize("counts, expected", [
    (dict(D=-1), "0 <= D"),
    (dict(X=-1), "0 <= X"),
    (dict(A=101), "A <= L"),
    (dict(V=99), "L <= V"),
    (dict(A=0, D=1), "D == 0 where A == 0"),
    (dict(D="x"), "not an integer"),
])
def test_each_rule(tmp_path, counts, expected):
    errors = trace_check.check_steps(write(tmp_path, HEADER, step(), step(**counts)))
    assert any(expected in e and "line 3" in e for e in errors), errors


def test_accepted_rows(tmp_path):
    rows = [step(A=0, L=0, X=0, D=0), step(D=40), step(V="NA", A="NA", L="NA", X="NA", D="NA"),
            step(X=250),               # X counts repeated checks
            step(X="NA", D=41)]        # skipped: one of the counts is NA
    assert trace_check.check_steps(write(tmp_path, HEADER, *rows)) == []
    assert trace_check.check_steps(write(tmp_path, HEADER)) == []  # nothing was routed


def test_extension_columns_only_at_the_end(tmp_path):
    assert trace_check.check_steps(write(tmp_path, HEADER + ",net", step() + ",5")) == []
    assert trace_check.check_steps(write(tmp_path, "net," + HEADER, "5," + step()))
    assert "fields" in trace_check.check_steps(write(tmp_path, HEADER + ",net", step()))[0]


def test_unusable_file(tmp_path):
    assert trace_check.check_steps(write(tmp_path)) and trace_check.check_batches(write(tmp_path))


def test_error_list_is_bounded(tmp_path):
    errors = trace_check.check_steps(write(tmp_path, HEADER, *[step(D=41)] * 5000))
    assert trace_check.MAX_ERRORS <= len(errors) < 2 * trace_check.MAX_ERRORS


def test_check_batches(tmp_path):
    assert BATCH_HEADER.split(",") == trace_check.BATCH_COLUMNS and len(trace_check.BATCH_COLUMNS) == 24
    assert HEADER.split(",") == trace_check.STEP_COLUMNS and len(trace_check.STEP_COLUMNS) == 23
    assert trace_check.check_batches(write(tmp_path, BATCH_HEADER, BATCH_ROW)) == []
    assert trace_check.check_batches(write(tmp_path, BATCH_HEADER.replace("sweep_us,wait_us", "wait_us,sweep_us")))
    more = ",dram_read_dense_B,dram_write_dense_B"
    assert trace_check.check_batches(write(tmp_path, BATCH_HEADER + more, BATCH_ROW + ",5,6")) == []
    wrong = [BATCH_HEADER.replace("valid,status", "status,valid") + more,
             BATCH_HEADER.replace("dram_read_B", "dram_read") + more,
             BATCH_HEADER.replace(",status", more + ",status")]
    for header in wrong:
        assert "line 1" in trace_check.check_batches(write(tmp_path, header, BATCH_ROW + ",5,6"))[0]
    assert "fields" in trace_check.check_batches(write(tmp_path, BATCH_HEADER + more, BATCH_ROW))[0]
    assert "fields" in trace_check.check_batches(write(tmp_path, BATCH_HEADER, BATCH_ROW + ",1"))[0]


def test_cli(tmp_path, capsys):
    steps = write(tmp_path, HEADER, step())
    batches = write(tmp_path, BATCH_HEADER, BATCH_ROW, name="batches.csv")
    assert trace_check.main([str(steps), str(batches)]) == 0
    assert trace_check.main([str(steps)]) == 0
    bad = write(tmp_path, HEADER, step(D=41), name="bad.csv")
    capsys.readouterr()
    assert trace_check.main([str(bad), str(batches)]) == 1
    assert "bad.csv" in capsys.readouterr().out
    assert trace_check.main([str(steps), str(steps)]) == 1  # the second file is not a batches file
