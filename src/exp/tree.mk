# make P36_EXPERIMENTAL_POOL=1 <targets>, started in the source folder: the same make runs in build-exp/on, a tree of links to the
# source. The flag changes the size of structs, and mixed objects link without an error, so the two builds never share a folder.
P36X_DIR ?= build-exp/on
P36X_GOALS := $(or $(MAKECMDGOALS),all)
.PHONY: $(P36X_GOALS)
$(firstword $(P36X_GOALS)):
	+@bash scripts/exp/tree.sh $(P36X_DIR)
	+@$(MAKE) -C $(P36X_DIR) P36_EXPERIMENTAL_POOL=1 P36X_TREE=1 $(P36X_GOALS)
$(filter-out $(firstword $(P36X_GOALS)),$(P36X_GOALS)): $(firstword $(P36X_GOALS))
	@:
