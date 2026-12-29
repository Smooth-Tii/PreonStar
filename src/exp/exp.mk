# Experimental pool (docs/exp/README.md). The Makefile reads this file once, after its lists of objects and source fragments.
# It only adds rules, list entries and prerequisites. No rule of the Makefile is replaced.
ifeq ($(P36_EXPERIMENTAL_POOL),1)

# make check stays with the tests of the main tree
.PHONY: check-exp
check-exp:

endif
