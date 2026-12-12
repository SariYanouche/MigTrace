"""Offline unit tests for MigTrace RQ4 Kotlin idiomaticity, J2K smells & bugfix diff classifier."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from migtrace.rq4_idioms import (
    analyze_file_pair,
    analyze_java_source,
    analyze_kotlin_source,
    classify_bugfix_diff,
)


def test_j2k_smell_vs_idiomatic_kotlin():
    java_src = """
    package com.example;
    import java.util.ArrayList;
    public class UserService {
        private String name;
        public String getName() { return name; }
        public void setName(String name) { this.name = name; }
        public int countItems(ArrayList<String> items) {
            if (items != null) {
                return items.size();
            }
            return 0;
        }
    }
    """
    j2k_smelly_kt = """
    package com.example;
    import java.util.ArrayList;
    // Comment with data class and when and ?. and !! should be IGNORED
    class UserService {
        lateinit var name: String;
        fun getName(): String { return name!!; }
        fun setName(n: String) { this.name = n; }
        fun countItems(items: ArrayList<String>?): Int {
            if (items != null) {
                return items!!.size;
            }
            val s = "not a !! or when or data class"
            return 0;
        }
    }
    """
    idiomatic_kt = """
    package com.example
    data class User(val name: String, val role: String = "member")
    object UserService {
        fun User.displayLabel(): String = "User: $name (${role})"
        fun countValid(items: List<String>?): Int =
            items?.filter { it.isNotBlank() }?.let { list ->
                when (list.size) {
                    0 -> 0
                    else -> list.size
                }
            } ?: 0
    }
    """
    res_j2k = analyze_file_pair(java_src, j2k_smelly_kt, idiomatic_kt)
    # Comments and string literals must NOT be counted as !! or data class
    assert res_j2k["not_null_assertion_count"] == 2, res_j2k
    assert res_j2k["lateinit_var_count"] == 1
    assert res_j2k["java_getter_setter_count"] == 2
    assert res_j2k["java_collection_remnant_count"] >= 1
    assert res_j2k["explicit_null_check_count"] == 1
    assert res_j2k["data_class_count"] == 0
    assert res_j2k["day60_analyzed"] == 1
    assert res_j2k["delta_not_null_per_kloc"] < 0
    assert res_j2k["delta_idiom_per_kloc"] > 0

    k_idio = analyze_kotlin_source(idiomatic_kt)
    assert k_idio["data_class_count"] == 1
    assert k_idio["object_decl_count"] == 1
    assert k_idio["extension_fn_count"] == 1
    assert k_idio["when_expr_count"] == 1
    assert k_idio["safe_call_count"] >= 2
    assert k_idio["elvis_count"] == 1
    assert k_idio["scope_fn_count"] >= 1
    assert k_idio["collection_pipeline_count"] >= 1
    assert k_idio["string_template_count"] == 2
    assert k_idio["primary_ctor_prop_count"] == 2
    assert k_idio["default_param_count"] == 1
    assert k_idio["not_null_assertion_count"] == 0
    assert k_idio["idiom_variety_count"] >= 8


def test_bugfix_diff_root_cause_classifier():
    diff_npe = """--- a/Foo.kt
+++ b/Foo.kt
@@ -10,2 +10,2 @@
-val x = user!!.name
+val x = user?.name ?: "guest"
"""
    c1 = classify_bugfix_diff("fix NPE in Foo", diff_npe)
    assert c1["cause_null_safety"] == 1
    assert c1["cause_interop"] == 0

    diff_interop = """--- a/Api.kt
+++ b/Api.kt
@@ -5,1 +5,2 @@
+@JvmStatic
 fun create(): Api = Api()
"""
    c2 = classify_bugfix_diff("Fix Java caller access", diff_interop, rf_types=["Change Method Access Modifier"])
    assert c2["cause_interop"] == 1

    diff_type = """--- a/Repo.kt
+++ b/Repo.kt
@@ -3,1 +3,1 @@
-fun load(id: Int): String
+fun load(id: Long): String?
"""
    c3 = classify_bugfix_diff("Fix signature mismatch", diff_type, rf_types=["Change Parameter Type", "Change Return Type"])
    assert c3["cause_type_signature"] == 1
