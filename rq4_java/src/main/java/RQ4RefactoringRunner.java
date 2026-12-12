import com.github.gumtreediff.actions.model.Action;
import org.apache.commons.lang3.tuple.ImmutablePair;
import org.eclipse.jgit.lib.Repository;
import org.refactoringminer.api.GitHistoryRefactoringMiner;
import org.refactoringminer.api.GitService;
import org.refactoringminer.api.Refactoring;
import org.refactoringminer.api.RefactoringHandler;
import org.refactoringminer.astDiff.models.ASTDiff;
import org.refactoringminer.astDiff.models.ProjectASTDiff;
import org.refactoringminer.rm1.GitHistoryRefactoringMinerImpl;
import org.refactoringminer.util.GitServiceImpl;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.FileReader;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * Long-lived JVM batch runner for MigTrace RQ4 using RefactoringMiner 3.1.x.
 *
 * Input file format (tab-separated, one commit per line):
 *   <mode>\t<commit_sha>
 * where <mode> is:
 *   - "mig"  : runs diffAtCommit (captures both cross-language JavaToKotlinDiff AST metrics & refactorings)
 *   - "stab" : runs detectAtCommit (fast Kotlin PSI refactoring detection on stabilization commits)
 *
 * Output: JSONL (one JSON object per commit).
 */
public class RQ4RefactoringRunner {

    private static String esc(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\b': sb.append("\\b"); break;
                case '\f': sb.append("\\f"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.toString();
    }

    private static String jsonStrList(Set<String> items) {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (String it : items) {
            if (!first) sb.append(',');
            first = false;
            sb.append('"').append(esc(it)).append('"');
        }
        sb.append(']');
        return sb.toString();
    }

    private static String serializeRefactorings(List<Refactoring> refs) {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (Refactoring r : refs) {
            if (!first) sb.append(',');
            first = false;
            Set<String> leftFiles = new LinkedHashSet<>();
            Set<String> rightFiles = new LinkedHashSet<>();
            try {
                for (ImmutablePair<String, String> p : r.getInvolvedClassesBeforeRefactoring()) {
                    if (p.getLeft() != null) leftFiles.add(p.getLeft());
                }
            } catch (Throwable ignored) {}
            try {
                for (ImmutablePair<String, String> p : r.getInvolvedClassesAfterRefactoring()) {
                    if (p.getLeft() != null) rightFiles.add(p.getLeft());
                }
            } catch (Throwable ignored) {}
            boolean crossLang = false;
            for (String lf : leftFiles) {
                if (lf.endsWith(".java")) {
                    for (String rf : rightFiles) {
                        if (rf.endsWith(".kt")) {
                            crossLang = true;
                            break;
                        }
                    }
                }
            }
            String rType = r.getRefactoringType() != null ? r.getRefactoringType().getDisplayName() : r.getName();
            String desc = r.toString();
            if (desc != null && desc.length() > 500) desc = desc.substring(0, 500);
            sb.append('{')
              .append("\"type\":\"").append(esc(rType)).append("\",")
              .append("\"desc\":\"").append(esc(desc)).append("\",")
              .append("\"left_files\":").append(jsonStrList(leftFiles)).append(',')
              .append("\"right_files\":").append(jsonStrList(rightFiles)).append(',')
              .append("\"cross_lang\":").append(crossLang ? "true" : "false")
              .append('}');
        }
        sb.append(']');
        return sb.toString();
    }

    private static String serializeDiffs(Set<ASTDiff> diffs) {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (ASTDiff d : diffs) {
            if (!first) sb.append(',');
            first = false;
            String srcPath = d.getSrcPath() != null ? d.getSrcPath() : "";
            String dstPath = d.getDstPath() != null ? d.getDstPath() : "";
            int srcNodes = 0, dstNodes = 0, mappings = 0;
            int ins = 0, del = 0, upd = 0, mov = 0, totalActions = 0;
            try {
                if (d.src != null && d.src.getRoot() != null) srcNodes = d.src.getRoot().getMetrics().size;
                if (d.dst != null && d.dst.getRoot() != null) dstNodes = d.dst.getRoot().getMetrics().size;
            } catch (Throwable ignored) {}
            try {
                if (d.getAllMappings() != null) mappings = d.getAllMappings().size();
            } catch (Throwable ignored) {}
            try {
                if (d.editScript != null) {
                    for (Action a : d.editScript.asList()) {
                        totalActions++;
                        String cls = a.getClass().getSimpleName().toLowerCase();
                        if (cls.contains("insert")) ins++;
                        else if (cls.contains("delete")) del++;
                        else if (cls.contains("update")) upd++;
                        else if (cls.contains("move")) mov++;
                    }
                }
            } catch (Throwable ignored) {}
            sb.append('{')
              .append("\"src\":\"").append(esc(srcPath)).append("\",")
              .append("\"dst\":\"").append(esc(dstPath)).append("\",")
              .append("\"src_nodes\":").append(srcNodes).append(',')
              .append("\"dst_nodes\":").append(dstNodes).append(',')
              .append("\"mappings\":").append(mappings).append(',')
              .append("\"actions\":").append(totalActions).append(',')
              .append("\"ins\":").append(ins).append(',')
              .append("\"del\":").append(del).append(',')
              .append("\"upd\":").append(upd).append(',')
              .append("\"mov\":").append(mov)
              .append('}');
        }
        sb.append(']');
        return sb.toString();
    }

    public static void main(String[] args) throws Exception {
        String repoPath = null;
        String commitsPath = null;
        String outPath = null;
        int timeoutSec = 90;

        for (int i = 0; i < args.length; i++) {
            if ("--repo".equals(args[i]) && i + 1 < args.length) repoPath = args[++i];
            else if ("--commits".equals(args[i]) && i + 1 < args.length) commitsPath = args[++i];
            else if ("--out".equals(args[i]) && i + 1 < args.length) outPath = args[++i];
            else if ("--timeout".equals(args[i]) && i + 1 < args.length) timeoutSec = Integer.parseInt(args[++i]);
        }
        if (repoPath == null || commitsPath == null || outPath == null) {
            System.err.println("Usage: RQ4RefactoringRunner --repo <dir> --commits <tsv> --out <jsonl> [--timeout 90]");
            System.exit(2);
        }

        List<String[]> tasks = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(commitsPath, StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String[] parts = line.split("\t");
                if (parts.length >= 2) {
                    tasks.add(new String[]{parts[0].trim(), parts[1].trim()});
                }
            }
        }

        GitService gitService = new GitServiceImpl();
        GitHistoryRefactoringMiner miner = new GitHistoryRefactoringMinerImpl();
        final int tSec = timeoutSec;

        try (Repository repo = gitService.openRepository(repoPath);
             BufferedWriter bw = new BufferedWriter(new FileWriter(outPath, StandardCharsets.UTF_8))) {

            ExecutorService exec = Executors.newSingleThreadExecutor();
            try {
                for (String[] task : tasks) {
                    final String mode = task[0];
                    final String sha = task[1];
                    long t0 = System.currentTimeMillis();
                    String status = "ok";
                    String errMsg = "";
                    String refsJson = "[]";
                    String diffsJson = "[]";

                    Callable<String[]> job = () -> {
                        if ("mig".equals(mode)) {
                            ProjectASTDiff pad = miner.diffAtCommit(repo, sha);
                            List<Refactoring> refs = pad != null && pad.getRefactorings() != null ? pad.getRefactorings() : new ArrayList<>();
                            Set<ASTDiff> diffs = pad != null && pad.getDiffSet() != null ? pad.getDiffSet() : new LinkedHashSet<>();
                            return new String[]{serializeRefactorings(refs), serializeDiffs(diffs)};
                        } else {
                            final List<Refactoring> collected = new ArrayList<>();
                            miner.detectAtCommit(repo, sha, new RefactoringHandler() {
                                @Override
                                public void handle(String commitId, List<Refactoring> refactorings) {
                                    if (refactorings != null) collected.addAll(refactorings);
                                }
                            }, tSec);
                            return new String[]{serializeRefactorings(collected), "[]"};
                        }
                    };

                    Future<String[]> fut = exec.submit(job);
                    try {
                        String[] res = fut.get(tSec, TimeUnit.SECONDS);
                        refsJson = res[0];
                        diffsJson = res[1];
                    } catch (TimeoutException te) {
                        fut.cancel(true);
                        status = "timeout";
                        errMsg = "exceeded " + tSec + "s";
                        // Recreate executor if thread is stuck in CPU loop
                        exec.shutdownNow();
                        exec = Executors.newSingleThreadExecutor();
                    } catch (Throwable ex) {
                        Throwable cause = ex.getCause() != null ? ex.getCause() : ex;
                        status = "error";
                        errMsg = cause.getClass().getSimpleName() + ": " + (cause.getMessage() != null ? cause.getMessage() : "");
                        if (errMsg.length() > 300) errMsg = errMsg.substring(0, 300);
                    }

                    long elapsedMs = System.currentTimeMillis() - t0;
                    bw.write("{\"mode\":\"" + esc(mode) + "\",\"sha\":\"" + esc(sha) + "\",\"status\":\"" + esc(status)
                            + "\",\"elapsed_ms\":" + elapsedMs + ",\"error\":\"" + esc(errMsg)
                            + "\",\"refactorings\":" + refsJson + ",\"diffs\":" + diffsJson + "}\n");
                    bw.flush();
                }
            } finally {
                exec.shutdownNow();
            }
        }
        // Explicitly exit so any lingering non-daemon threads from timed-out futures don't hang the JVM
        System.exit(0);
    }
}
