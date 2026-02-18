# .latexmkrc — custom dependency for glossaries
# Tells latexmk to run makeglossaries when the .glo file changes.
add_cus_dep('glo', 'gls', 0, 'run_makeglossaries');
add_cus_dep('acn', 'acr', 0, 'run_makeglossaries');

sub run_makeglossaries {
    if ( $silent ) {
        system "makeglossaries -q '$_[0]'";
    } else {
        system "makeglossaries '$_[0]'";
    }
}

push @generated_exts, 'glo', 'gls', 'glg', 'acn', 'acr', 'alg';
