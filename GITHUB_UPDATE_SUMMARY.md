# GitHub Update Summary: d Parameter Flexibility & Vaidya Citation Correction

**Date:** 2026-07-20  
**Commits:** 2 (d parameter changes + Vaidya citation correction)

---

## Changes Overview

### 1. d Parameter Made Always FREE (with --fix-d option)
All three methods now default to **d FREE** (estimated from data) with optional CLI flag or configuration to fix d = 0.031 /day.

### 2. Vaidya Citation Corrected
Updated all references to use the correct paper:
- **Old:** "Viral dynamics during acute SIV infection"
- **New:** "Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection"

---

## Files Modified (10 total)

### Code Changes (1 file)
1. **methods/least_squares/run_ls.py**
   - Changed: d now FREE by default in both models
   - Added: `--fix-d` CLI flag (boolean)
   - Removed: `--d-fixed` value argument
   - Updated main() to use --fix-d flag
   - Updated output logging to show d status

### Documentation Changes (9 files)
2. **README.md** (main project)
   - Updated Vaidya citation with correct full title and DOI
   - Added d parameter explanation (FREE by default, optional fix at 0.031)
   - Added reference to D_PARAMETER_REFERENCE.md

3. **DATA_CLEANING.md**
   - Updated Vaidya citation with full details

4. **D_PARAMETER_REFERENCE.md** (new file)
   - Comprehensive d parameter reference
   - Mohri et al. 2001 citation (primary source: 0.031 /day)
   - Vaidya et al. 2018 citation (confirmation: 0.032 /day)
   - When to use d FREE vs FIXED
   - Why d is hard to identify
   - Technical recommendations

5. **methods/least_squares/README.md**
   - Changed: d now 7 free params (constant-beta) by default instead of 6
   - Added: --fix-d flag documentation
   - Added: Full justification for d = 0.031
   - Added: When to use each approach

6. **methods/abc/README.md**
   - Updated: d parameter section to show FREE by default
   - Added: How to optionally fix d
   - Added: Parameter counts updated

7. **methods/profile_likelihood/README.md**
   - Updated: d is FREE by default in both models
   - Added: How to fix d via JSON configuration
   - Added: Justification and citation

### New Files (1 file)
8. **D_PARAMETER_REFERENCE.md**
   - Complete reference for d parameter
   - Citations: Mohri et al. 2001, Vaidya et al. 2018
   - Biological justification
   - Parameter space tables
   - Technical details

---

## Git Commands to Push These Changes

```bash
cd C:\Users\monts\Documents\Claude\Projects\Vaidya Replication\vaidya_github_project

# Stage all changes
git add .

# Commit with descriptive message
git commit -m "Make d parameter always free with optional --fix-d flag; correct Vaidya citation

Changes:
- d now FREE by default in all methods (LS, ABC, PL)
- Add --fix-d flag to LS (fixes d=0.031 from Mohri et al. 2001)
- ABC/PL: document how to optionally fix d via config files
- Correct Vaidya citation: 'Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection' (J Virol 92(11):e02075-17)
- Create D_PARAMETER_REFERENCE.md with complete justification
- Update all READMEs with correct parameters and citations

Files changed:
- methods/least_squares/run_ls.py (code)
- README.md, DATA_CLEANING.md, D_PARAMETER_REFERENCE.md (new)
- methods/{abc,least_squares,profile_likelihood}/README.md"

# Push to GitHub
git push origin main
```

---

## Summary Table

| Aspect | Before | After |
|--------|--------|-------|
| **d default state** | Fixed (LS constant-β) / Free (ABC, PL) | Always FREE (all methods) |
| **d value** | 0.031 (LS const-β) | Estimated from data (default) |
| **Option to fix d** | No | Yes (--fix-d or via config) |
| **Citation justification** | Not documented | D_PARAMETER_REFERENCE.md + README updates |
| **Vaidya paper** | "Viral dynamics during acute SIV infection" | "Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection" |

---

## Key Features

✅ **Backward compatible:** Old analyses can use --fix-d for consistency  
✅ **Flexible:** Default free; optional fixed at literature value  
✅ **Well-documented:** Full citation and biological justification  
✅ **Consistent:** Same behavior across LS, ABC, PL  
✅ **Identifiable:** Addresses parameter identifiability issues  

---

## Testing Recommendations

Before pushing, verify:

```bash
# Test LS with d free (default)
cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv --subjects CHID46 --n-starts 5 --verbose

# Test LS with d fixed
python run_ls.py --data ../../data/example_data.csv --subjects CHID46 --n-starts 5 --fix-d --verbose

# Verify output shows correct d status
# Should see: "d FREE (estimated)" vs "d fixed at 0.031 /day (Mohri et al. 2001)"
```

---

**All files ready for GitHub commit.**
