# Experimental pool (docs/exp/README.md). The Makefile reads this file once, after its lists of objects and source fragments.
# It only adds rules, list entries and prerequisites. No rule of the Makefile is replaced.
ifeq ($(P36_EXPERIMENTAL_POOL),1)

P36X_CFLAGS := $(GPU_CFLAGS) -Isrc/exp -Isrc/exp/pool
P36X_HDRS := $(wildcard src/exp/*.h src/exp/pool/*.h) src/p36.h src/p36_rpc.h src/core/p36_rpc_boundary.h src/p36_qstage_pick.h
P36X_TESTS := tests/test_qstage_wire

$(P36X_TESTS): tests/%: tests/exp/%.c p36_rpc.o $(P36X_HDRS)
	$(CC) $(P36X_CFLAGS) -o $@ $< p36_rpc.o $(LDLIBS)

# make check stays with the tests of the main tree
.PHONY: check-exp p36x-clean
check-exp: $(P36X_TESTS)
	./tests/test_qstage_wire

clean: p36x-clean
p36x-clean:
	rm -f $(P36X_TESTS)

endif
